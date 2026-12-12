# `ouroboros`

<!-- readmeter:views -->
![README](https://github.com/LIghtJUNction/gh-readmeter/releases/download/portfolio-readmeters/repo-1479963333.gif)![README views (estimated)](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.github.com%2Frepos%2FLIghtJUNction%2Fgh-readmeter%2Freleases%2Fassets%2F872106717&query=%24.download_count&label=README%20%E6%9F%A5%E7%9C%8B%E6%AC%A1%E6%95%B0%EF%BC%88%E4%BC%B0%E7%AE%97%EF%BC%89&style=flat-square&labelColor=24292f&color=087f70)
<!-- /readmeter:views -->

Ouroboros is a CPU-only experiment in self-modifying programs and small learning agents. It generates x86-64 machine code at runtime, evaluates candidate changes, and installs selected implementations directly in its executable code. The native binary is written in GNU assembly for Linux and runs without libc. The repository also contains separate Python experiments for language training, architecture search, and a local Codex agent.

## How the native agent works

- **Runtime code replacement.** The native agent uses [`jit`](https://github.com/asmrsh/jit) and [`hotplug`](https://github.com/asmrsh/hotplug) to replace three entry points. `ouro_active_solver` runs a generated solver. `ouro_active_policy` implements a computational graph with configurable activation and skip connections. `ouro_active_mind_step` runs the selected recurrent architecture, activation, and optional mathematical primitive.
- **Reusable mathematical primitives.** The solver can promote learned operations into four basis slots (`B0`–`B3`) and compose them into deeper programs through the `BAS` opcode.
- **Text and tool use.** The fixed-point recurrent model in [`src/agent_mind.s`](src/agent_mind.s) starts with random weights and learns through online gradient updates. Its 48-token vocabulary includes characters, an end-of-sequence marker, a tool-result marker, and six built-in tools (`jit_eval`, `math_add`, `math_mul`, `mem_store`, `mem_load`, and `introspect`).
- **Native architecture proposals.** The live recurrent model emits the fields of candidate architectures as private numeric tokens. The binary scores the resulting genomes on its built-in curriculum and hotplugs an improvement into the running process.
- **Open Responses and checkpointing.** The native HTTP server exposes `POST /v1/responses`. The program atomically saves its learned weights, recurrent architecture, and engine state together. It can also resume older engine-only checkpoints.

The Ouroboros distribution consists only of the executable and its model weights. Open Responses is its external service interface. The training dashboard is a separate development tool with its own server and files.

## Scoring candidate changes

The engine scores generated code on task performance, size, and whether it survives a decompile-and-recompile round trip. A trivial `nop` or `ret` stub can round-trip perfectly, so the score also rewards solving the task. The size penalty discourages growth unless it improves the score.

`ouro_mdl_score` combines those terms in a minimum-description-length objective used by computational graph and recurrent architecture evolution.

$$\mathcal{J}_{\text{MDL}} = \max\!\Big(0,\ \underbrace{\mathcal{S}_{\text{capability}}}_{\text{ZPD + speech + tools}} - \underbrace{\lambda \cdot \mathcal{L}_{\text{quine}}}_{\text{self-decompile error}} - \underbrace{\beta \cdot |\text{desc\_bytes}|}_{\text{description length}}\Big)$$

The round-trip error is 100 minus the percentage of matching bytes. `ouro_quine_align_step` reads the generated solver bytes, predicts an instruction sequence, recompiles it, and compares the result with the original bytes. The implementation uses $\lambda=2$ and $\beta=1$.

## Quick start

Build and run the native agent on x86-64 Linux with [asmr](https://github.com/asmrsh/asmr).

```sh
asmr sync
asmr build
./build/ouroboros --gens 80 --seed 42
```

`asmr.reuse.lock` pins the JIT and Hotplug functions and the GAS string macro
used by this build. If updating a checkout with the old full-package archives,
remove the old generated `.asmr/lib/libhotplug.a` and `.asmr/lib/libjit.a`
before rebuilding so the linker uses the sparse archive.

To run the agent continuously, start the local server with a checkpoint path.

```sh
./build/ouroboros --gens 0 --serve 8765 --state brain.ouro
```

Send a request to the native OpenResponses endpoint.

```sh
curl -s -X POST http://127.0.0.1:8765/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"ouroboros-0.4.0","input":"add 7 5"}'
```

The native server also provides model discovery and SSE responses for Codex. For a local text smoke test, start the binary with `--mind-weights build/language.oulm --serve 8765 --serve-only` and configure a Codex provider with base URL `http://127.0.0.1:8765/v1` and model `ouroboros-0.4.0`. Streamed message arrays feed the current user text and up to 508 bytes of earlier user and assistant messages into the recurrent model. Older complete messages are evicted as needed. SSE carries the completed message and response.

To serve a stock-tokenizer Qwen3 ASML checkpoint in the same process as Open Responses, link the decoder from a local `llm.asm` checkout. The build uses NASM and GNU binutils. The resulting binary requires AVX2, FMA, and F16C, and loads the weights directly at startup.

```sh
bash experiments/build_native_responses.sh ../llm.asm
./build/ouroboros-transformer --serve 8765 --serve-only --transformer-weights /path/to/model.asmbin
```

Send the conversation as an `input` array with user, assistant, system, or developer text messages. The server also accepts a single input string, and `instructions` supplies the opening system message. An HTTP request can occupy up to 256 KiB. Each message can contain up to 65,535 decoded UTF-8 bytes. The model export sets the context window, which the server caps at 16,384 tokens. Use `--context 16384` with `experiments/export_native_transformer.py` to export a compatible checkpoint with the larger window. Consecutive requests reuse matching prompt tokens in the KV cache. The transformer defaults to 512 generated tokens and accepts up to 2,048 through `max_output_tokens`, subject to the available context and a 16 KiB output buffer. A response cut short by the output limit carries the `incomplete` status in JSON and SSE. The Codex provider uses the same URL and model ID as above.

Use `--transformer-threads N` to set the CPU inference thread count from 1 through 64. The default is six threads.

To start the native server and an isolated Codex client together, run the launcher from the project directory. It uses four CPU threads and an available loopback port, and stops the native server when Codex exits.

```sh
python3 -B experiments/local_codex_gpu.py --native run
```

The launcher loads `build/native-transformer-17b-code-execution-16k-v1/model.asmbin` by default. Set `OUROBOROS_NATIVE_WEIGHTS` for another compatible checkpoint, `OUROBOROS_NATIVE_THREADS` for another thread count, or `OUROBOROS_CODEX_PORT` for a fixed port.

When Codex offers `exec_command`, the model can return one function call with a program and exact arguments. A tool frame whose only field is `argv` is also accepted for this tool. The server encodes the arguments for Codex's terminal tool. Codex runs the command under its sandbox and sends the call and its matching `function_call_output` in the next `input` array. The model sees the captured output and can answer or request another command.

After two consecutive failures for identical arguments in the current user turn, a third attempt returns a message explaining that the command failed twice. A different command can still be called.

When terminal calling is enabled, malformed tool frames return an error message inside the response. A frame cut off by the output limit still carries the `incomplete` status in JSON and SSE.

The native Transformer also accepts Codex's free-form `apply_patch` tool when the client advertises it as a custom tool. The model proposes a patch, Codex applies it under its workspace permissions, and the next request includes the tool's receipt.

Launch with `python3 -B experiments/local_codex_gpu.py --native run --workspace-write` to offer the patch tool and allow Codex to edit the current workspace.

Add `--transformer-live` to enable in-process readout learning with a trusted local client. Copy learning uses a single-line successful receipt from a matching `cat -- PATH` call emitted by the same process. A matching answer reinforces its token and position pairs. For an exact-copy exercise, set `metadata` to `{"ouroboros_live_target":"exact_receipt"}` on the request that carries the tool result. The assembly runtime uses a completed mistaken answer to raise the expected token's score and lower the chosen token's score at their first difference, including early end of sequence. Weights learned in exact-copy exercises apply to fresh matching receipts marked for exact copying.

Set `ouroboros_live_target` to `exact_trial` to stage a correction in private memory after a mistaken answer. Then use `exact_guard` on fresh matching receipts with two distinct lines of text, both different from the training line. The assembly runtime decodes each guard using both the active readout and the candidate, and returns the active answer to the caller. It installs the candidate only if the candidate fixes at least one answer and preserves every exact answer from the active readout. A regression, two guards without a gain, or a separate update to the active readout discards the candidate.

Use `exact_self_trial` to let the running Transformer choose the candidate. After a mistaken answer, it reviews its own response and the tool result in a private turn. Its highest-scoring decision token selects abstention, raising the expected token and lowering the chosen token together, or changing only one of those scores. The server returns the original answer and uses the same two independent guards before committing the selected edit.

Use `exact_arch_trial` to let the Transformer also select the scope of a readout connection. It can keep a connection at one output position or key it to the preceding token so the same projection can apply at a different position. A shared candidate must repair a validation output whose first mistake was at a different position from the training mistake. It must also preserve the answers that already pass. The architecture menu uses its own decision logits. It shares the existing validation and checkpoint mechanism with `exact_self_trial`.

Use `exact_graph_trial` to let the model compose the two connections independently. Its first generated digit chooses the scope of the edge that raises the expected token. The second digit, generated with the first in context, chooses the scope of the edge that lowers the mistaken token. For either field, `0` means the original output position, `1` through `8` match the token that many positions back, and `9` omits the edge. The runtime offers only distances that exist in the current answer. Any candidate with a shared edge must pass the same cross-position validation before it is published.

Use `exact_search_trial` to let guard results influence those two-digit proposals. The runtime records guard outcomes against the entire recipe and the token error that prompted it. A remembered rejection makes that recipe unavailable for the same error, and the model scores the remaining fields when the exercise recurs. If it exhausts the available recipes, it can abstain. With a live-state file, recipe feedback survives a restart even when the candidate leaves the readout unchanged.

Use `exact_confirm_trial` when a candidate needs a separate confirmation after the two search guards. Before sending the training receipt, choose a fresh 128-bit nonce and commit to the confirmation receipt using `ouroboros_live_commitment`, a 16-digit lowercase hexadecimal SipHash-2-4 digest. The first and second 16-digit words of the nonce are the SipHash key words. Hash the exact UTF-8 line after the terminal receipt's final line ending has been removed. Keep the nonce and confirmation line private until both `exact_guard` requests have been evaluated. Then send a fresh matched receipt tagged `exact_confirm` with the 32-digit lowercase hexadecimal key in `ouroboros_live_nonce`. See the reference calculation in [the native live tests](tests/native_transformer_live.py).

The two default search guards must show a gain and preserve any previously exact answer. The confirmation must fix another previously incorrect answer. Sharing also requires a fix at a different output position in at least one of these evaluations. The server ignores early, mismatched, or repeated screening receipts as confirmations and keeps the candidate out of serving weights and checkpoints until confirmation succeeds.

To screen with an ordered suite of two to eight guards, include `ouroboros_live_guard_suite` on the `exact_confirm_trial` request. Build the commitments from the last guard back to the first. For each guard, generate a fresh 128-bit nonce and compute SipHash-2-4 over the raw receipt line followed by the next commitment as eight little-endian bytes. Use eight zero bytes for the final guard's next commitment. Send the first commitment as a 16-digit lowercase hexadecimal string. On each `exact_guard`, send the current guard's nonce in `ouroboros_live_nonce` and its next commitment in `ouroboros_live_guard_next`. Keep the separate confirmation nonce private until the entire suite passes. A submission with a missing reveal, a mismatched receipt, or a receipt already used by the trial leaves the suite at its current position. A regression discards the candidate immediately.

For a terminal task with a computed answer, set `ouroboros_live_objective` to `double_line_count` alongside the confirmation workflow's existing metadata. The process must have emitted a matching literal `wc -l -- PATH` call. It parses the unsigned count from the successful single-line receipt and computes its double in assembly. The model sees the original terminal output. The confirmation commitment covers the original `wc` output line, including the filename. Corrections and recipe feedback for this objective stay separate from exact-copy tasks. Use `exact_receipt` with the same objective to use the accepted readout without opening a trial. State containing objective-specific corrections or feedback uses the `OURLIVE7` format.

When a positional line-count candidate regresses on a correct answer, the process saves that answer's activation at the changed position. It builds an orthogonal basis from up to four distinct controls for the same error and active readout generation. Later positional proposals subtract half of the update direction's projection onto that basis before normalizing the update. The model still chooses the connections. Once the basis contains two or more controls, first-position proposals get separate recipe feedback for that number of controls. The model may retry a recipe after learning a new direction. Each candidate goes through screening and fresh confirmation, and each receipt used to shape the direction is ineligible for confirmation. State with contextual recipe feedback uses `OURLIVE8`. Accepted weights and recipe feedback can survive restart. The activation basis remains in memory.

After at least two regressions for a first-position error in the line-count task, the model privately chooses a linear or activation-gated connection before choosing the edges. Feedback from guard outcomes adjusts the two choices and rules out each operator once all of its recipes have failed for that context. The gate places its threshold above the highest saved control score and below the training activation's score. Each gated connection applies a fixed logit adjustment only when its activation score exceeds that threshold. The existing guard and confirmation rules decide whether to install the candidate. For a controlled comparison, set `ouroboros_live_gate` to `activation` or `linear` on an `exact_confirm_trial`. Gate weights and their separate recipe feedback use `OURLIVE9`.

To give the gate positive examples from different prompts or filenames, send up to three witnessed mistakes using `exact_gate_example` under the line-count objective before opening a trial. The runtime retains examples of the same first-token error and active weights, and uses them only for fitting the gate. The threshold separates the saved controls from both the training activation and the extra examples. A receipt used as an extra example cannot serve as a guard or confirmation for that candidate. These examples stay in the current process.

Guard results also update a small table of decision scores. A promoted edit gains preference, while a candidate rejected for regression or lack of gain loses preference. The runtime applies the adjustment only when the same expected and mistaken token pair recurs at the same output position. Unrelated decisions retain the model's original scores. Stale candidates supply no learning signal. A failed state write before the atomic rename rolls back the pending score adjustment.

The first accepted example hotpatches a sparse residual readout into the running process. For corrections, the runtime sizes the update from the observed score gap and caps its magnitude. It stages all changes and checks available row capacity before applying them. Each pending call can be used once.

Use `--transformer-live-state /path/to/readout.ourlive` with `--transformer-live` to keep the validated readout and the decision scores across restarts. In this mode a trial must pass `exact_guard` validation before it changes the readout, and `exact_receipt` uses the current readout for inference. If a guard rejects a model-chosen edit, the server can save the feedback with zero changed rows. The state file is tied to the original ASML model by a CRC32C checksum over its full contents. The server reserves a sibling `.lock` file for exclusive access, atomically replaces the state file when validation produces a change, and reloads it before opening the HTTP listener. Persistent state requires SSE4.2. Omit the state option to keep updates in memory for the current server lifetime.

To train the native terminal selector, pass a new checkpoint path to the experiment script, then serve it in Codex.

```sh
bash experiments/train_native_terminal.bash build/native-terminal.ouro
./build/ouroboros --state build/native-terminal.ouro --serve 8765 --serve-only
```

The selector learns from the model's hidden state and from words and character trigrams in the request. It can read a file, count newline characters with `wc -l`, list directory entries, or abstain. It accepts a single backtick-quoted relative path and requests the advertised `exec_command` function. Codex executes the command under its sandbox. The native server matches the receipt by call ID and copies the returned text.

A two-step prompt can ask to list a quoted directory and then read or count lines in its only entry. Use `then` after the directory path to separate the instructions. The model selects an action for each clause. The second call requires a matching successful listing and a single valid basename from its output. For example, ask “List entries in the directory `inbox` using the terminal then read the only file using the terminal.”

For contextual teaching, `<res>` in a reply target trains the model to emit its existing result token. The token uses a result produced by a built-in tool during that turn, or can copy text supplied from the preceding turn's matching terminal receipt or an earlier quoted user value. The copy path preserves UTF-8 bytes and accepts spans up to 128 bytes.

The `input` field accepts three forms.

- Prompts such as `add 7 5`, `eval 42`, `status`, and `hi` go through the recurrent model. Built-in tools run inside the native model and the answer is returned as a `message`. Tool calls sent to the client use the tools offered through Open Responses.
- `teach:<prompt>=><reply>` updates the recurrent model with a prompt and an expected reply.
- `stop` shuts down the server and saves the configured checkpoint.
- Set `max_output_tokens` to request a different decoding budget. The default is 28 steps and the native limit is 255 steps. Normal text uses one step per character.

Other x86-64 GNU assembly projects can use the same request decoder and response encoder through the [standalone Open Responses library](include/openresponses/README.md). It includes a small example that links and runs without Ouroboros.

## Command-line options

| Flag | Default | Description |
| --- | --- | --- |
| `--gens N` | `30` | Generations to run (`0` = infinite continuous evolution) |
| `--seed N` | `42` | Initial xorshift64* PRNG seed |
| `--state FILE` | *(none)* | Native checkpoint (auto-resumes if present and saves on exit or signal) |
| `--mind-weights FILE` | *(none)* | Initialize from OULM weights when no checkpoint has been loaded |
| `--save-every-s S` | `0` | Optional periodic checkpoint interval in seconds (`0` = zero mid-run disk I/O) |
| `--serve PORT` | `0` | Start the native OpenResponses server on `127.0.0.1:PORT` |
| `--serve-only` | off | Serve the loaded model with automatic evolution disabled |
| `--text-train FILE` | *(none)* | Train next-character prediction in the native binary |
| `--code-text` | off | Train and score multiline source records by their original ASCII bytes |
| `--train-core` | off | Backpropagate into embeddings and recurrent weights in ReLU/Vanilla mode |
| `--text-softmax` | off | Train token probabilities with a fixed-point softmax objective |
| `--text-eval FILE` | *(none)* | Score next-character predictions, optionally after training |
| `--reply-eval` | off | Score complete generated replies from a dialogue TSV |
| `--accept-reply-gain` | off | Save a training candidate only if its complete-reply score improves |
| `--reply-search N` | off | Try output weight mutations scored on freely generated replies |
| `--dialogue-tsv` | off | Read single-turn prompt and reply pairs with a tab separator |
| `--keep-prompt` | off for new checkpoints | Feed the prompt state into every reply step |
| `--pool-prompt` | off for new checkpoints | Use the mean of all prompt states to condition the reply |
| `--separate-dialogue-head` | off for new checkpoints | Give dialogue replies their own output matrix and bias |

## Native language pretraining

```sh
./build/ouroboros --seed 42 --train-core --text-train corpus.txt \
  --text-eval held-out.txt --state build/language-native.ouro
```

The binary reads plain text one line at a time, starts with a fresh recurrent state on each line, and scores characters and sentence endings. The model uses a small ASCII vocabulary. By default, training updates the output layer. With `--train-core`, it also trains the embeddings and recurrent weights through four steps of history. Running `--text-eval` alone leaves the checkpoint untouched.

With `--text-softmax`, each target updates the readout using the estimated probabilities of the tokens available in that mode. With `--train-core`, the same probability error is backpropagated into the recurrent model. The trainer uses a fixed-point exponential table and keeps fractional updates during each run. It saves ordinary native weights.

Use `--reply-eval --dialogue-tsv --text-eval validation.tsv` to score free generation against complete reference replies. A reply counts only when the model emits the expected text and then the end token. Tool and result tokens count as misses. With `--accept-reply-gain`, the binary scores the checkpoint before and after training, then saves the candidate only if it scores strictly higher. Use a separate test set to measure the selected candidate.

To search weights using sequence rewards, run `--reply-search N --dialogue-tsv --state mind.ouro --text-train reward.tsv --text-eval validation.tsv`. The program proposes small changes to the dialogue output weights and bias. It scores the complete replies generated on the reward corpus and uses the number of matching prefix characters to break ties. It keeps the search result on disk only if complete replies improve on the separate validation corpus. Use this after supervised fine-tuning.

To fine-tune a native checkpoint for single-turn replies, add `--dialogue-tsv` and give each corpus a prompt and reply on each line, separated by one tab. The prompt sets the recurrent state. Only reply characters and the end-of-reply token count as targets. The same flag applies to both the training and evaluation files.

```sh
./build/ouroboros --state build/language-native.ouro --train-core --dialogue-tsv \
  --text-train dialogue-train.tsv --text-eval dialogue-held-out.tsv
```

The experimental `--keep-prompt` mode feeds the encoded prompt into each reply transition. Train with this mode before serving it. The checkpoint records the mode, and the current binary restores it automatically. Older binaries require an earlier checkpoint.

`--pool-prompt` uses the mean of the prompt states, including early characters, to condition the first prediction and every later reply step. The checkpoint records the selected mode. During truncated backpropagation, the mean is treated as a fixed input.

A row that begins with a tab replays plain pretraining text during dialogue fine-tuning. Its text starts at the sentence boundary and uses the original next-character objective. Interleave replay rows with dialogue rows to train both objectives in the same run. Evaluate with separate dialogue and plain-text files to measure each objective independently.

Use `--evidence-tsv` to train a reply that refers to a previous tool result. Each row has three tab-separated columns for the serialized dialogue prompt, evidence, and target reply. Byte `0x1d` in the target marks where to insert the evidence. Rows with an empty evidence column train ordinary replies. Use bytes `0x1e` and `0x1f` for line breaks and tabs inside the evidence or target. Evidence can be up to 128 bytes. `--reply-eval` substitutes each row's evidence and scores the complete generated reply without calling tools.

For a multi-turn training row, use the same `u: ` and `a: ` role prefixes as the native server. Separate those messages within the prompt column with ASCII Record Separator (byte `0x1e`). End the prompt with the latest user message, then place the expected reply after the tab. Both training and serving use the same history encoder. A serialized training prompt can contain up to 1023 bytes.

To fine-tune only the dialogue output layer, add `--separate-dialogue-head` to a dialogue-only training run without `--train-core`. The program initializes the new layer from the language layer. Dialogue training and Open Responses use the new layer, while plain-text training and evaluation keep using the original one. The extended checkpoint stores both and restores the dialogue layer automatically.

An experimental build can use more recurrent units. After `asmr sync`, run `bash experiments/build_native_width.bash 96` to build `build/native-width-96/ouroboros`. Use a new checkpoint for each width because the parameter shapes differ. The default build uses 24 units.

On CPUs with AVX2 and operating-system support for YMM registers, the native runtime vectorizes the recurrent matrix and output-layer products. Both paths use the same fixed-point arithmetic and checkpoint format. Set `OURO_FORCE_SCALAR=1` when running the experimental build script to build a scalar comparison binary.

For source code, build with `bash experiments/build_native_width.bash 48 --code-bytes`. The resulting `build/native-width-48-code/ouroboros` preserves case, all printable ASCII characters, tabs and line feeds. Pass `--code-text --text-train FILE --text-eval FILE` to train and score multiline examples. Use ASCII Record Separator (byte `0x1e`) between source files. The score compares the predicted byte with the original byte, including whitespace, and counts an end token per record. Use the matching code-byte build to load the checkpoint.

For multilingual text, build with `bash experiments/build_native_width.bash 48 --utf8-bytes`. Train `build/native-width-48-utf8/ouroboros` on UTF-8 text with `--code-text` or UTF-8 conversations with `--dialogue-tsv`. Start with a new checkpoint for this vocabulary. The native decoder supports two-, three-, and four-byte code points, including Chinese text and emoji. Replies use byte-level decoding and stop at a complete character when they reach the output limit.

The UTF-8 terminal selector learns from individual Unicode characters and adjacent character pairs in the request after quoted paths are masked. For supervised examples, send `teach:external PROMPT=>LABEL` in a non-streaming request. Labels are `r` for reading, `c` for counting lines, `l` for listing a directory, and `n` for abstaining. Example Chinese and English prompts are in `experiments/native_terminal_curriculum_zh.tsv` and `experiments/native_terminal_curriculum.tsv`. The selector weights save alongside the dialogue model. Older UTF-8 checkpoints retain their existing selector weights and initialize the added weights to zero.

Use backticks around a relative UTF-8 path in a terminal request. The UTF-8 build accepts `然后` and `接着` as well as English `then` for a directory listing followed by reading or counting lines. The next command uses the single basename returned by the matching successful listing. Multiple entries, a failed listing, or a mismatched receipt end the chain. The Open Responses client executes both commands.

For two independent terminal actions, write one quoted path in each clause and join the clauses with `then`, `然后`, or `接着`. The selector chooses a read-only action for each clause. Ouroboros sends the second command after the first succeeds and returns both outputs in request order after the second receipt. Keep the two outputs short enough to fit in the 511-byte response buffer.

After code pretraining, use `--infill-tsv --text-train FILE` to fine-tune on code with a missing span. Each row contains prefix, suffix and target, separated by tabs. Inside a field, encode a line feed as byte `0x1e` and a tab as byte `0x1f`. Use `--reply-eval --text-eval FILE` to score complete generated spans. To generate one span, pass `--state FILE --infill PREFIX SUFFIX` to the same code-byte binary. It writes just the generated source bytes to standard output.

Add `--reply-arch-search` to a training and validation run on a saved checkpoint. Use `--infill-tsv` for code or `--dialogue-tsv` for dialogue. The native process tries model-generated architectures and single-field variants of the current architecture within the supported recurrent model. Each trial adapts a fresh copy of the same starting output layer on `--text-train`. It selects a candidate by complete training replies, then tests the installed candidate on `--text-eval`. Saving requires more exact validation replies than both the original checkpoint and the output-layer-only update. Use separate unseen examples to measure generalization.

The search can assign different recurrent operators to two groups of hidden units. It explores splitting the layer near one quarter, one half, or three quarters of its width. Saved checkpoints record the split and the second operator, and older unsplit checkpoints load as before. Mixed layers support inference and output-layer training. Separate `--train-core` runs can also update the recurrent matrix and embeddings of ReLU layers that use Vanilla, Residual, or a mix of those two operators.

Combine `--reply-arch-search` with `--train-core` to train the supported architectures and the weight-only control with the same starting embeddings, recurrent matrix, output layer, and JIT backend. Add `--reply-select FILE` to rank the trials on a separate TSV. `--text-train` supplies weight updates and `--text-eval` decides whether to save the selected candidate. An additional test set can measure the saved model's generalization.

For a verifier that can try alternatives, add `--infill-candidates N` with a count from 1 to 16. Output contains distinct, completed candidates separated and terminated by NUL bytes. Successful greedy output comes first. Alternatives each fork one of the first 32 decoding steps to the second, third or fourth choice and then continue decoding normally. A verifier can assemble and test each candidate in order.

The code-byte server can also drive verification through streaming Open Responses. Send a user message containing `infill:` followed by a newline, the source prefix, ASCII Record Separator (byte `0x1e`), and the suffix. Advertise a function named `verify_infill` that accepts a string `fragment`. Return `pass` or `fail` as the text of the matching tool result. Ouroboros proposes the next candidate after a failure and returns the verified fragment after a pass. The client owns assembly, tests, and any subsequent file edits.

For an explicit write, use `infill-apply:` followed by a newline and three fields separated by ASCII Record Separator. Send a backtick-quoted relative path, then the full source prefix and suffix around the gap. Advertise `verify_apply_infill` with the string fields `path`, `prefix`, `suffix` and `fragment`. The client tests each proposal and atomically replaces the designated gap only if the file still matches the expected source. Return `fail` to try another candidate, `stale` to stop after a source change, or `applied` after replacement. Ouroboros checks the tool receipt against the original path, source and proposed fragment.

Use `infill-learn:` with the same fields and verifier as `infill:` to enable experimental learning. After a matching `pass`, the assembly process can update its dialogue output layer. It keeps an update only when greedy decoding reproduces the verified fragment and up to eight recently retained examples. A graceful stop with `--state` saves the learned weights. The rehearsal examples live in memory for the current server session.

Start the code-byte server with `--serve-only --infill-guard FILE` to protect existing completions during `infill-learn:` updates. `FILE` uses the same prefix, suffix and target TSV format and takes up to 64 rows. At startup the native process retains the rows the loaded model already completes exactly. It rejects an empty, invalid, or entirely incorrect set. If an update breaks a retained row, the process tries smaller fractions of the update and restores the original weights if those also fail. Guard examples are used for evaluation. Evaluate on a separate set to measure how well the updated model generalizes.

## PyTorch language experiments

```sh
asmr build
python3 experiments/pretrain_language.py
./build/ouroboros --language-weights build/language.oulm 'emma walks to ' 'ben reads a book '
```

Training uses PyTorch on CPU and predicts the next character in a small generated English corpus. It trains the existing 24-unit RNN's embedding, recurrent matrix, and output layer with the native fixed-point arithmetic in the forward pass. The script checks the exported weights against the assembly decoder and reports accuracy on held-out sentences and unseen sentence patterns.

The decoder prints one suffix per prefix and requires only the native binary and the exported weights. To serve those weights directly, use `./build/ouroboros --mind-weights build/language.oulm --serve 8765 --serve-only`. Use `--output` with a different path for a new training run.

The larger experiment pretrains on books from the NLTK Gutenberg corpus, fine-tunes on typed digit comparison prompts, and runs policy-gradient updates with a reward for an exact answer. It scores unseen digit pairs, new wording, and two-digit inputs through the assembly decoder. The command downloads the corpus into memory. Pass `--corpus` to use a local copy of NLTK's `gutenberg.zip`.

```sh
python3 -B experiments/train_language_stages.py
./build/ouroboros --language-weights build/language-stages/rl.oulm 'max of 3 and 7: '
```

The architecture search tries the native recurrent topologies and searches over activation, fixed-point scaling, and learning rate. It trains every candidate on the same batches, mutates early leaders, and advances the best candidates to larger training budgets. Validation loss and CPU training time determine which model advances. An entire unseen book is reserved for the final comparison.

```sh
python3 -B experiments/search_language_architecture.py
./build/ouroboros --language-weights build/language-architecture/winner.oulm 'once upon a '
```

The search writes the selected architecture and weights to `winner.oulm`, the original configuration to `baseline.oulm`, and the remaining finalists to `challenger-*.oulm`. The measurements in `search.json` include a fresh-seed comparison. The assembly decoder loads the architecture and weights from each file.

## Recursive evolution experiment

```sh
python3 -B experiments/evolve_language.py
python3 -B experiments/evolve_language.py --complete build/recursive-language/champion.pt 'once upon a '
python3 -B experiments/evolve_language.py --resume build/recursive-language/champion.pt \
  --generations 6 --output build/recursive-language-next
```

This CPU experiment uses an editable graph. Descendants can change the input representation, block widths and connections, readout, and training recipe while inheriting compatible weights. The proposal policy learns from offspring results. Periodic trials give a variant policy feedback and compare the quality of its subsequent proposals with the incumbent's. The book split and evaluation objective stay fixed. The final report includes controls with random proposals and with weight training alone.

The Python runtime executes the variable-size graph. Its checkpoint stores the learned model, proposal policy, policy optimizer, and generation state so a later run can continue the same lineage.

## Local Codex agent experiment

For local Codex chat, the launcher loads the merged 1.7B code-execution checkpoint onto CUDA. It requires the trained checkpoint and a CUDA-enabled PyTorch environment. Run these commands in separate terminals from the repository:

```sh
python3 -B experiments/local_codex_gpu.py serve
python3 -B experiments/local_codex_gpu.py chat
```

The development gateway listens on `127.0.0.1:11846` by default. The chat command gives Codex its own state directory under `build/local-codex-client` and loads the short prompt in `experiments/local_agent_instructions.md`. It skips project instructions and disables skills, MCP, and plugins for the local session. Codex retains read-only terminal access and sends the sandbox and working directory context. Set `OUROBOROS_CODEX_PORT` in both terminals to use another port, or set `OUROBOROS_CHECKPOINT` when starting the gateway to load a different merged checkpoint.

If Codex asks about folder access, select **Open restricted** to use the workspace with project configuration disabled.
The gateway stops terminal calls that repeat with identical results and reports incomplete tool calls as an error message.

To try the evaluated 8B preference checkpoint, first install the local `ouroboros-agent:8b-receipt-preference-v1` Ollama tag and start Ollama. Launch the gateway and Codex together:

```sh
python3 -B experiments/local_codex_gpu.py --8b run
```

The combined command chooses an available loopback port and closes the gateway when Codex exits. Set `OUROBOROS_8B_MODEL` to use another installed checkpoint. You can also operate the gateway and client in separate terminals:

```sh
python3 -B experiments/local_codex_gpu.py --8b serve
python3 -B experiments/local_codex_gpu.py --8b chat
```

The 8B launcher uses port `11848` and a 4096-token context, checks full GPU placement, and unloads the model on exit if it loaded the model itself.

This experiment uses Qwen3 base models with attention adapters trained locally on CPU. It evaluates bilingual dialogue and terminal use through Codex. The exporter merges the adapted tensors into the original GGUF and preserves the remaining quantized tensors.

Start the Responses gateway with the installed model tag and the tokenizer used during training. The example uses the local `ouroboros-agent:06b-direct-native-v1` checkpoint, an 8192-token context, and CPU inference. Codex runs model-selected commands under its own sandbox.

```sh
model=ouroboros-agent:06b-direct-native-v1
PYTHONPATH=build/local-agent-compat python3 -B experiments/local_responses_gateway.py \
  --context 8192 --cpu-only --qwen-template build/qwen3-0.6b-train-base \
  --raw-model "$model" --multi-step-model "$model" --nonthinking-tool-model "$model" \
  --advertise-model "$model" --exec-argv-only --stop-repeated-exec
```

In a second terminal, run a local Codex request with per-invocation configuration.

```sh
codex exec -m ouroboros-agent:06b-direct-native-v1 --ignore-user-config --sandbox read-only \
  --disable goals --disable unified_exec \
  -c 'model_provider="ouroboros"' \
  -c 'model_providers.ouroboros.name="Local Ouroboros"' \
  -c 'model_providers.ouroboros.base_url="http://127.0.0.1:11844/v1"' \
  -c "model_instructions_file=\"$PWD/experiments/local_agent_instructions.md\"" \
  'Read README.md and summarize this project in one paragraph.'
```

The workflow curriculum adds command chaining, recovery from command failures, verified file changes, and broader conversation. The benchmark runs real Codex commands in temporary fixture directories. It checks command results and filesystem changes separately from the model's final message.

Set `OUROBOROS_CODEX_BIN` to an absolute Codex executable path to keep the client version fixed across benchmark runs. The workflow and session reports record the selected version.

```sh
python3 -B experiments/benchmark_local_workflows.py ouroboros-agent:workflows \
  --base-url http://127.0.0.1:11845/v1 --output build/workflows-report.jsonl
PYTHONPATH=build/local-agent-compat python3 -B experiments/benchmark_agent_dialogue.py ouroboros-agent:workflows \
  --tokenizer build/qwen3-0.6b-train-base --output build/dialogue-report.jsonl
```

Use `--raw-model ouroboros-agent:workflows --multi-step-model ouroboros-agent:workflows` when starting a gateway for the workflow model.

For an assembly inference comparison, export a merged local Qwen3 checkpoint with NumPy, NASM, and a local `llm.asm` checkout. The export directory contains the static decoder and its Q8 weights. The experimental gateway below uses the checkpoint's original chat template and tokenizer and sends token IDs to the decoder.

```sh
checkpoint=build/code-agent-17b-gpu-runtime-turns-v1/merged
native=build/native-transformer-17b-runtime-v1
model=ouroboros-native-17b
python3 -B experiments/export_native_transformer.py --model "$checkpoint" \
  --llm-asm ../llm.asm --output "$native" --context 8192
"$native/asm-llm" -m "$native/model.asmbin" --pretok -p '用一句话解释什么是文件扩展名。'
PYTHONPATH=build/local-agent-compat python3 -B experiments/local_responses_gateway.py \
  --port 11848 --asm-model-dir "$native" --qwen-template "$checkpoint" \
  --raw-model "$model" --multi-step-model "$model" --nonthinking-tool-model "$model" \
  --advertise-model "$model" --exec-argv-only --context 8192 --threads 6 --output-tokens 160
```

Run `python3 -B experiments/probe_codex_local.py ouroboros-native-17b --base-url http://127.0.0.1:11848/v1 --timeout 100` to test a real terminal read with Codex through the development gateway. Ouroboros's in-process architecture search operates on its recurrent model.

The 8B experiment reads the installed Qwen3 GGUF through a memory map, dequantizes one frozen block at a time, and trains only the last block's query and value LoRA projections. Repair examples use captured command output and exit status. Training and deployment share the same non-thinking tool prefill.

```sh
python3 -B experiments/grounded_repair_curriculum.py \
  --train build/repair-train.jsonl --dev build/repair-dev.jsonl
base_gguf="$(ollama show --modelfile qwen3:8b | awk '/^FROM/{print $2;exit}')"
PYTHONPATH=build/local-agent-compat python3 -B experiments/train_local_agent_layerwise.py \
  --gguf "$base_gguf" --tokenizer build/qwen3-0.6b-train-base \
  --train build/repair-train.jsonl --dev build/repair-dev.jsonl \
  --steps 40 --output build/repair-8b-run
```

The output includes `training.json`, `adapter.pt`, and a portable `adapter.gguf`. If your runtime supports loading LoRA adapters, use `FROM qwen3:8b` and `ADAPTER /absolute/path/to/adapter.gguf`. The installed Ollama backend rejected LoRA at inference time, so this experiment imported a merged GGUF using the existing exporter.

Pass `--prefix-cache build/frozen-prefix-cache` to reuse CPU activations across runs with matching frozen weights, calculation settings, and token sequences. Cache files store float32 activations. Different batch padding can produce small floating-point differences.

Pass `--device cuda` to run the frozen blocks and final adapter updates on a CUDA GPU. The trainer dequantizes one frozen block at a time and stores the completed prefix activations in host memory. CUDA and CPU use separate prefix cache entries.

```sh
PYTHONPATH=build/local-agent-compat python3 -B experiments/export_local_agent_gguf.py \
  --base "$base_gguf" --adapter build/repair-8b-run/adapter.pt --output build/repair-8b-run/merged.gguf
```

Use `--raw-model MODEL --nonthinking-tool-model MODEL` on the gateway to select the training prefill.
Add `--advertise-model MODEL` to publish the model and the configured context window to the local Codex client.
For clients that register a flat function tool with the Codex app server, repeat `--forward-tool NAME` to send the selected tool schemas and results to the model. Codex handles execution.
Use `--label-custom-tool-results` to include the source tool name with custom tool receipts in raw model prompts.
Use `--exec-argv` with a model trained on the argument-array schema to pass exact arguments for a single executable. The `cmd` form remains available for shell pipelines and redirections.
The repair model is registered locally as `ouroboros-agent:8b-repairs`. Its Codex service uses `http://127.0.0.1:11846/v1`.

The 8B preference experiment uses observed failed Codex trajectories and verified reference commands. The project benchmark checks filesystem changes and actual command output. The session benchmark uses one ephemeral Codex thread to test whether the model can carry facts across turns and combine them with live terminal output.

```sh
python3 -B experiments/benchmark_codex_session.py ouroboros-agent:8b-preferences \
  --base-url http://127.0.0.1:11847/v1 --output build/codex-session-report.jsonl
python3 -B experiments/benchmark_agent_projects.py ouroboros-agent:8b-preferences \
  --base-url http://127.0.0.1:11847/v1 --output build/codex-project-report.jsonl
```

Use `--scenario handoff` with the session benchmark to check whether the model can carry a corrected assignment across turns, read back a configuration edit, and then restore the original file state.
The `--scenario lookup` option tests a registered lookup function followed by a terminal command in the same thread. Start the gateway with `--forward-tool fixture_lookup` for this scenario.
Use `--scenario mixed_native` with the same lookup-tool option to test four turns in one Codex thread: a plain reply, a registry lookup, a native repair verified by an independent executable test, and a follow-up that reports both tool results.

The gateway can continue a tool-call JSON fragment once before sending it to Codex. With `--stop-repeated-exec`, it can stop repeated or alternating commands with unchanged results, including commands that exit successfully. Leave that option off when measuring the model's own recovery behavior.

With `--exec-argv-only`, the gateway validates terminal arguments and gives the model one chance to correct a rejected call. A second invalid call ends the turn with a message confirming that no command ran.

If a `cat` command fails on an `@`-prefixed filename, the gateway can point out the literal path already present in the current request. The model decides whether to issue another command.

## Sample run (`v0.4.0`)

Selected output from `./build/ouroboros --gens 80 --seed 42`.

```text
=== ouroboros v0.4.0 | pure x86_64 learnable speech+tool agent + self-modifying arch (CPU) ===
[gen 2] zpd=456 sig=0x698f9e0f | loss=0 steps=0  [quine] FIXED-POINT 100% (recompile(decompile(self_bin)) == self_bin, 16B exact, total_fixed_points=1)
[gen 5] zpd=456 sig=0x40e51397 | loss=0 steps=0  [quine] FIXED-POINT 100% (recompile(decompile(self_bin)) == self_bin, 104B exact, total_fixed_points=2)
  [meta] GRAPH_HOTPLUG #3 jit=78B act=BasisB   skip=SkipGate shift=5/7 score=4252->4794
  [mind:trained] acc=96% arch=ReLU    /Vanilla  hotplugs=0 | hi -> " ok"  add 7 5 -> [tool:math_add  ] "sum=12"  eval 42 -> [tool:jit_eval  ] "jit=136"  status -> [tool:introspect] "gen=80"
=== Summary: gens=80 hotplug_rewrites=65 concepts=64 basis=4 graph_rewrites=9 max_depth=8 nn_updates=65 evals=245158 elapsed=181 ms ===
```

The `gpu/` directory contains experimental PTX and Vulkan compute kernels. The default build and test suite run on CPU.

## Documentation

[Project documentation](https://asmrsh.github.io/ouroboros/) is generated from the package manifest and assembly source. Run `asmr docs` to open the same reference locally.
