"""Generate raw text on CPU from a local Transformers checkpoint."""

import json
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import islice
from threading import Lock

import torch
from transformers import AutoModelForCausalLM


TURN_END = "<|im_end|>"


class LocalHF:
    def __init__(self, name, model_path, tokenizer, threads, checkpoint=None, copy_head=None,
                 literal_read_head=None, tool_result_head=None, dialogue_state_head=None, dialogue_renderer=None,
                 repair_read_head=None, python_patch_head=None, python_retry_head=None, python_patch_generator=None,
                 grounded_python_delta=False, python_location_head=None, normalize_python_delta=False, python_pool_ranker=None,
                 python_aux_generator=None, response_adapter=None, device="cpu"):
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested for local inference, but is unavailable.")
            if any((copy_head, literal_read_head, tool_result_head, dialogue_state_head, repair_read_head,
                    python_patch_head, python_retry_head, python_patch_generator, python_location_head,
                    python_pool_ranker, python_aux_generator, response_adapter)):
                raise ValueError("CUDA local inference requires a merged model without auxiliary heads or adapters.")
        self.name = name
        self.tokenizer = tokenizer
        torch.set_num_threads(threads)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True).eval()
        self.checkpoint_step = None
        if checkpoint is not None:
            self.load_sft_checkpoint(model_path, checkpoint)
        self.response_adapter = None
        if response_adapter is not None:
            from response_lora import ResponseLoRA

            self.response_adapter = ResponseLoRA(self.model, model_path, response_adapter)
        self.eos = self.model.config.eos_token_id
        token_ids = set(tokenizer.get_vocab().values())
        model_vocab = self.model.config.vocab_size
        if (self.eos is None or tokenizer.eos_token_id != self.eos or not token_ids
                or min(token_ids) < 0 or max(token_ids) >= model_vocab):
            raise ValueError("The local tokenizer's vocabulary and EOS must fit the model.")
        self.unmapped_token_ids = sorted(set(range(model_vocab)) - token_ids)
        self.copy_head = None
        if copy_head is not None:
            if checkpoint is not None:
                raise ValueError("A copy head must be attached to its original exported model.")
            self.load_copy_head(model_path, copy_head)
        self.literal_read_head = None
        self.repair_read_head = None
        if checkpoint is not None and (literal_read_head is not None or repair_read_head is not None):
            raise ValueError("Read heads must be attached to their original exported model.")
        if literal_read_head is not None:
            self.literal_read_head, self.literal_read_thresholds = self.load_read_head(model_path, literal_read_head, "literal")
        if repair_read_head is not None:
            self.repair_read_head, self.repair_read_thresholds = self.load_read_head(model_path, repair_read_head, "repair_request")
        self.python_patch_head = None
        self.python_retry_head = None
        if python_retry_head is not None and python_patch_head is None:
            raise ValueError("Python patch retries require an initial patch ranker.")
        if python_patch_head is not None:
            if checkpoint is not None:
                raise ValueError("A Python patch ranker must be attached to its original exported model.")
            self.python_patch_head = self.load_python_patch_head(model_path, python_patch_head)
        if python_retry_head is not None:
            self.python_retry_head = self.load_python_patch_head(model_path, python_retry_head, "retry")
        self.tool_result_head = None
        if tool_result_head is not None:
            if checkpoint is not None:
                raise ValueError("A terminal result head must be attached to its original exported model.")
            self.load_tool_result_head(model_path, tool_result_head)
        self.dialogue_state = None
        if dialogue_state_head is not None:
            if checkpoint is not None or dialogue_renderer is None:
                raise ValueError("Dialogue evidence selection requires its exported model and renderer.")
            self.load_dialogue_state(model_path, dialogue_state_head, dialogue_renderer, threads)
        self.python_patch_generator = None
        self.python_patch_delta = False
        self.python_line_replacement = False
        self.python_patch_focus = False
        self.grounded_python_delta = grounded_python_delta
        self.normalize_python_delta = normalize_python_delta
        if python_patch_generator is not None:
            from local_responses_gateway import RawQwen

            generator_tokenizer = RawQwen(python_patch_generator).tokenizer
            self.python_patch_generator = LocalHF(f"{name}-patch", python_patch_generator, generator_tokenizer, threads)
            descriptor = python_patch_generator / "patch-format.json"
            if descriptor.is_file():
                patch_format = json.loads(descriptor.read_text(encoding="utf-8"))
                self.python_patch_delta = patch_format["delta"]
                self.python_line_replacement = patch_format.get("replacement", False)
                self.python_patch_focus = patch_format.get("focus", False)
                if not all(type(flag) is bool for flag in (self.python_patch_delta, self.python_line_replacement, self.python_patch_focus)):
                    raise ValueError("The patch format flags must be booleans.")
                if self.python_patch_delta and self.python_line_replacement:
                    raise ValueError("A patch generator must specify one output format.")
        if grounded_python_delta and not self.python_patch_delta:
            raise ValueError("Source-constrained generation requires a fragment-format Python generator.")
        if self.python_line_replacement and python_location_head is None:
            raise ValueError("A Python line replacement decoder requires a trained line locator.")
        if self.python_patch_focus and (not grounded_python_delta or python_location_head is None):
            raise ValueError("A focused fragment decoder requires source-constrained decoding and a line locator.")
        self.python_aux_generator = None
        self.python_aux_focus = False
        if python_aux_generator is not None:
            if not grounded_python_delta or python_location_head is None:
                raise ValueError("An auxiliary Python generator requires constrained decoding and a line locator.")
            from local_responses_gateway import RawQwen

            descriptor = json.loads((python_aux_generator / "patch-format.json").read_text(encoding="utf-8"))
            self.python_aux_focus = descriptor.get("focus", False)
            if descriptor.get("delta") is not True or type(self.python_aux_focus) is not bool:
                raise ValueError("The auxiliary Python generator must use the fragment output format.")
            self.python_aux_generator = LocalHF(f"{name}-aux-patch", python_aux_generator,
                                                RawQwen(python_aux_generator).tokenizer, threads)
        self.python_location_head = None
        if python_location_head is not None:
            if checkpoint is not None or not (grounded_python_delta or self.python_line_replacement):
                raise ValueError("The Python line locator requires its exported model and a compatible generator.")
            self.load_python_location_head(model_path, python_location_head)
        self.python_pool_head = None
        if python_pool_ranker is not None:
            if checkpoint is not None or python_patch_generator is None:
                raise ValueError("The Python pool ranker requires its exported model and a generator.")
            self.python_pool_head = self.load_python_patch_head(model_path, python_pool_ranker, "generated")
        if device == "cuda":
            self.model.to(device)
        self.lock = Lock()

    def load_python_location_head(self, model_path, head_path):
        from python_patch_location import LineHead
        from sft_code_agent import identity

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state.get("mode") != "location" or state["width"] != self.model.config.hidden_size
                or state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")):
            raise ValueError("The Python line locator belongs to a different model or tokenizer.")
        head = LineHead(state["width"], state["rank"])
        head.load_state_dict(state["weights"], strict=True)
        self.python_location_head = head.eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def python_patch_locations(self, request, diagnostic, source, attempts):
        from python_patch_location import encode_locations, ranked_lines

        with self.lock:
            (encoded,) = encode_locations(self, [(request, diagnostic, source)])
            order = ranked_lines(self.python_location_head, encoded)
        tried = Counter(line for line, _, _ in attempts)
        return sorted(order, key=lambda line: tried[line] // 2)[:3]

    def load_python_patch_head(self, model_path, head_path, mode="initial"):
        from python_patch_choices import PatchRanker
        from sft_code_agent import identity

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state.get("mode", "initial") != mode or state["width"] != self.model.config.hidden_size
                or state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")):
            raise ValueError("The Python patch ranker belongs to a different model or tokenizer.")
        head = PatchRanker(state["width"], state["rank"])
        head.load_state_dict(state["weights"], strict=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return head.eval()

    def python_patch_candidates(self, request, diagnostic, source, attempts=()):
        if self.python_patch_generator is None:
            return
        from python_patch_generation import answer, grounded_deltas, line_replacements, parse, prompt

        tried = {(line, replacement) for line, replacement, _ in attempts}
        generator = self.python_patch_generator
        if self.python_line_replacement:
            locations = self.python_patch_locations(request, diagnostic, source, attempts)
            replies = (answer(line, reply) for line in locations
                       for reply in line_replacements(generator, request, diagnostic, source, line, attempts))
        elif self.grounded_python_delta:
            choices = [] if self.python_patch_focus else [None]
            if self.python_location_head is not None:
                locations = self.python_patch_locations(request, diagnostic, source, attempts)
                if locations:
                    choices = [{line} for line in locations]
            decoders = [(generator, self.python_patch_focus)]
            if self.python_aux_generator is not None:
                decoders.append((self.python_aux_generator, self.python_aux_focus))
            reply_groups = (grounded_deltas(decoder, request, diagnostic, source, attempts, beams=3, lines=lines,
                                            normalize=self.normalize_python_delta, focus=focus)
                            for lines in choices for decoder, focus in decoders if lines is not None or not focus)
            replies = (reply for group in reply_groups for reply in group)
        else:
            text = prompt(request, diagnostic, source, attempts, delta=self.python_patch_delta)
            limit = generator.context_limit(2048)
            if len(generator.tokenizer.encode(text, add_special_tokens=False)) > limit - 96:
                return
            raw = generator.request("/api/generate", {"model": generator.name, "prompt": text, "raw": True,
                                    "options": {"temperature": 0, "num_ctx": limit, "num_predict": 96}})["response"]
            replies = [raw]
        for reply in replies:
            patch = parse(reply, source, tried, delta=self.python_patch_delta)
            if patch is not None:
                tried.add(patch)
                yield patch

    @torch.inference_mode()
    def rank_python_patch_pool(self, request, diagnostic, source, choices):
        from python_patch_choices import encode, inputs

        if self.python_pool_head is None or len(choices) < 2:
            return choices
        with self.lock:
            states = encode(self.model, self.tokenizer, inputs(request, diagnostic, source, choices))
            if states is None:
                return choices
            order = self.python_pool_head(states).flatten().argsort(descending=True, stable=True).tolist()
        return [choices[index] for index in order]

    @torch.inference_mode()
    def python_patch(self, request, diagnostic, source, attempts=()):
        generated = self.python_patch_candidates(request, diagnostic, source, attempts)
        if self.python_pool_head is None:
            patch = next(generated, None)
            if patch is not None:
                return patch
        else:
            pool = list(islice(generated, 9))
            ranked = self.rank_python_patch_pool(request, diagnostic, source, pool)
            if ranked:
                return ranked[0]
        if self.python_patch_head is None:
            return None
        from python_patch_choices import candidates, encode, inputs, retry_inputs

        tried = {(line, replacement) for line, replacement, _ in attempts}
        choices = [item for item in candidates(source) if item not in tried]
        if not choices:
            return None
        head = self.python_patch_head
        texts = inputs(request, diagnostic, source, choices)
        if attempts and self.python_retry_head is not None:
            head = self.python_retry_head
            texts = retry_inputs(request, diagnostic, source, choices, attempts[-1])
        with self.lock:
            features = encode(self.model, self.tokenizer, texts)
            if features is None:
                return None
            index = int(head(features).flatten().argmax())
        return choices[index]

    def load_read_head(self, model_path, head_path, mode):
        from literal_read_head import LiteralReadHead, PATH_THRESHOLD, ROUTE_THRESHOLD
        from sft_code_agent import identity

        if mode == "repair_request":
            from repair_read_curriculum import PATH_THRESHOLD, ROUTE_THRESHOLD

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state.get("mode", "literal") != mode or state["width"] != self.model.config.hidden_size
                or state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")):
            raise ValueError("The read head belongs to a different stage, model, or tokenizer.")
        head = LiteralReadHead(state["width"], state["rank"])
        head.load_state_dict(state["weights"], strict=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        return head.eval(), (max(ROUTE_THRESHOLD, state["route_threshold"]), max(PATH_THRESHOLD, state["path_threshold"]))

    def load_dialogue_state(self, model_path, head_path, renderer_path, threads):
        from dialogue_state import DialogueState, SLOTS
        from local_responses_gateway import RawQwen
        from sft_code_agent import identity

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")
                or state["width"] != self.model.config.hidden_size):
            raise ValueError("The dialogue evidence head belongs to a different model or tokenizer.")
        self.dialogue_state = DialogueState(state["width"], state["rank"])
        self.dialogue_state.load_state_dict(state["weights"], strict=True)
        self.dialogue_state.eval()
        self.state_threshold = state["threshold"]
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.renderer_raw = RawQwen(renderer_path)
        if not set(SLOTS.values()) <= self.renderer_raw.tokenizer.get_vocab().keys():
            raise ValueError("The dialogue renderer must have the trained fact markers.")
        self.renderer = LocalHF("dialogue-renderer", renderer_path, self.renderer_raw.tokenizer, threads)

    @torch.inference_mode()
    def dialogue_reply(self, messages):
        if self.dialogue_state is None or not messages or messages[-1]["role"] not in ("tool", "user"):
            return None
        from dialogue_state import DATE, OTHER_RESPONSE, PLAN, decode, encode, render_request, source_text, sources, substitute
        from literal_read_head import PATH, READ, candidates
        from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY

        history = sources(messages)
        user = next((content for role, content in reversed(history) if role == "User"), "")
        if not user or (messages[-1]["role"] == "user" and READ.search(user) and candidates(user)):
            return None
        evidence = source_text(history)
        if (not PLAN.search(evidence) or DATE.search(PATH.sub(" file ", evidence)) or OTHER_RESPONSE.search(user)
                or len(self.tokenizer.encode(evidence, add_special_tokens=False)) > 384):
            return None
        with self.lock:
            f, s, mask, offsets = encode(self.model, self.tokenizer, [evidence])
            facts = decode(evidence, offsets[0], self.dialogue_state(f, s, mask)[0], self.state_threshold)
        if facts is None:
            return None
        language = "Chinese" if any("\u3400" <= char <= "\u9fff" for char in user) else "English"
        context = [{"role": "system", "content": SYSTEM},
                   {"role": "user", "content": render_request(user, language)}]
        options = {"temperature": 0, "num_ctx": 2048, "num_predict": 80, "text_only": True}
        payload = self.renderer_raw.payload(self.renderer.name, context, [TOOL_ARGV_ONLY], options, nonthinking_tools=True)
        generated = self.renderer.request("/api/generate", payload)
        if generated["done_reason"] != "stop":
            return None
        return substitute(generated["response"].strip(), user, facts)

    def load_tool_result_head(self, model_path, head_path):
        from literal_read_head import LiteralReadHead
        from sft_code_agent import identity
        from tool_result_head import ROUTE_THRESHOLD, SPAN_THRESHOLD

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")
                or state["width"] != self.model.config.hidden_size):
            raise ValueError("The terminal result head belongs to a different model or tokenizer.")
        self.tool_result_head = LiteralReadHead(state["width"], state["rank"])
        self.tool_result_head.load_state_dict(state["weights"], strict=True)
        self.tool_result_head.eval()
        self.tool_result_thresholds = (max(ROUTE_THRESHOLD, state["route_threshold"]),
                                       max(SPAN_THRESHOLD, state["span_threshold"]))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def literal_result(self, request, stdout):
        if self.tool_result_head is None:
            return None
        from tool_result_head import answer_features, eligible, select_answer

        if not eligible(request):
            return None
        with self.lock:
            (row,) = answer_features(self.model, self.tokenizer, [(request, stdout)])
            return select_answer(self.tool_result_head, row, request, stdout, *self.tool_result_thresholds)

    def literal_read(self, request):
        if self.literal_read_head is None or len(request) > 1600:
            return None
        from literal_read_head import eligible_paths, features, select

        if request.startswith(("<environment_context>", "# AGENTS.md")):
            return None
        allowed = eligible_paths(request)
        if not allowed:
            return None
        with self.lock:
            (row,) = features(self.model, self.tokenizer, [request])
            return select(self.literal_read_head, row, *self.literal_read_thresholds, allowed=allowed)

    def repair_read(self, request, checked):
        if self.repair_read_head is None or len(request) > 1600 or request.startswith(("<environment_context>", "# AGENTS.md")):
            return None
        from literal_read_head import features, select
        from repair_read_curriculum import allowed_paths

        allowed = allowed_paths(request, checked)
        if not allowed:
            return None
        with self.lock:
            (row,) = features(self.model, self.tokenizer, [request])
            return select(self.repair_read_head, row, *self.repair_read_thresholds, allowed=allowed)

    def load_copy_head(self, model_path, head_path):
        from context_copy import ContextCopy
        from sft_code_agent import identity

        state = torch.load(head_path, map_location="cpu", weights_only=True)
        if (state["base_sha256"] != identity(model_path / "model.safetensors")
                or state["tokenizer_sha256"] != identity(model_path / "tokenizer.json")
                or state["template_sha256"] != sha256(self.tokenizer.chat_template.encode("utf-8")).hexdigest()):
            raise ValueError("This copy head was trained with a different model, tokenizer, or template.")
        self.copy_head = ContextCopy(self.model.config.hidden_size, state["rank"], self.tokenizer.all_special_ids)
        self.copy_head.load_state_dict(state["weights"], strict=True)
        self.copy_head.eval()

    def load_sft_checkpoint(self, model_path, checkpoint):
        from sft_code_agent import MARKERS, chat_template, identity

        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        signature = state["signature"]
        if (signature["initial_weight_sha256"] != identity(model_path / "model.safetensors")
                or signature["tokenizer_sha256"] != identity(model_path / "tokenizer.json")):
            raise ValueError("This SFT checkpoint belongs to a different base model or tokenizer.")
        for legacy in (False, True):
            template = chat_template(legacy)
            if sha256(template.encode("utf-8")).hexdigest() == signature["template_sha256"]:
                break
        else:
            raise ValueError("The checkpoint uses an unknown chat template.")
        self.tokenizer.chat_template = template
        self.tokenizer.add_special_tokens({"additional_special_tokens": [*MARKERS, *signature.get("extra_markers", ())]})
        self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        self.model.load_state_dict(state["weights"], strict=True)
        self.model.eval()
        self.checkpoint_step = state["step"]

    def context_limit(self, requested):
        return min(requested, self.model.config.max_position_embeddings)

    @torch.inference_mode()
    def request(self, path, data):
        if path != "/api/generate" or data["model"] != self.name or not data.get("raw") or data.get("stream"):
            raise ValueError("Local Transformers inference accepts only raw generation for its configured model.")
        options = data["options"]
        if options["temperature"] != 0:
            raise ValueError("Local Transformers inference expects greedy generation.")
        inputs = self.tokenizer(data["prompt"], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_count = inputs.input_ids.shape[1]
        context = self.context_limit(options["num_ctx"])
        budget = min(options["num_predict"], context - prompt_count)
        if not prompt_count or budget < 1:
            raise ValueError(f"The prompt uses {prompt_count} tokens in a {context}-token model window.")
        adapter = self.response_adapter.active() if self.response_adapter is not None else nullcontext()
        with self.lock, adapter:
            processors = None
            hook = None
            if self.copy_head is not None:
                from context_copy import CopyProcessor
                processor = CopyProcessor(self.copy_head, inputs.input_ids)
                hook = self.model.model.register_forward_hook(processor.capture)
                processors = [processor]
            try:
                restrictions = ([[self.tokenizer.convert_tokens_to_ids("<tool_call>")]]
                                if options.get("text_only") and "<tool_call>" in self.tokenizer.get_vocab() else None)
                tokens = self.model.generate(**inputs, do_sample=False, max_new_tokens=budget, use_cache=True,
                                             eos_token_id=self.eos, pad_token_id=self.eos, logits_processor=processors,
                                             suppress_tokens=self.unmapped_token_ids or None,
                                             stop_strings=[TURN_END], tokenizer=self.tokenizer, bad_words_ids=restrictions)
            finally:
                if hook is not None:
                    hook.remove()
        continuation = tokens[0, prompt_count:]
        ended_on_eos = bool(len(continuation) and continuation[-1] == self.eos)
        output = self.tokenizer.decode(continuation[:-1] if ended_on_eos else continuation,
                                       skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text, separator, _ = output.partition(TURN_END)
        return {"response": text, "prompt_eval_count": prompt_count, "eval_count": len(continuation),
                "done_reason": "stop" if separator or ended_on_eos or len(continuation) < budget else "length"}
