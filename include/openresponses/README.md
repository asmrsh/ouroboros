# Open Responses for x86-64 assembly

A freestanding GNU assembly library for the text subset of [Open Responses](https://www.openresponses.org/specification). It reads a JSON request with string input or extracts the last user text from a message array. It encodes a completed response or a single output item for SSE.

The caller provides HTTP and SSE framing, request routing, model inference, and tool execution. The codec uses caller-provided buffers and has no libc, heap allocation, or package dependencies.

## Integrate the library

Add this package's `include/` to the assembler's search path and include the guarded header. The functions use COMDAT, so multiple translation units can include it.

```gas
.include "openresponses/openresponses.inc"
```

For static linking, run `asmr build` in this package directory. Assemble your code with `--defsym OPENRESPONSES_DECLARATIONS_ONLY=1` and link it against `build/libopenresponses.a`. The same header supplies the descriptor offsets in both modes.

| Function | SysV x86-64 arguments | Return in `rax` |
| --- | --- | --- |
| `openresponses_input` | `rdi` JSON bytes, `rsi` byte length, `rdx` destination, `rcx` capacity | Decoded byte length, `-22` for unusable text input, or `-28` for insufficient capacity |
| `openresponses_decode_text` | `rdi` opening quote, `rsi` end pointer, `rdx` destination, `rcx` capacity | Decoded byte length or a negative error |
| `openresponses_value_end` | `rdi` JSON value pointer, `rsi` end pointer | Pointer immediately after the value, or zero |
| `openresponses_find_field` | `rdi` object pointer, `rsi` end pointer, `rdx` NUL-terminated ASCII key | Pointer to the matching JSON value, or zero |
| `openresponses_encode` | `rdi` destination, `rsi` capacity, `rdx` response descriptor | Encoded byte length, `-22` for a missing descriptor or model pointer, or `-28` for insufficient capacity |
| `openresponses_encode_tool_response` | `rdi` destination, `rsi` capacity, `rdx` response descriptor | Encoded response containing only the function call, or a negative error |
| `openresponses_encode_item` | `rdi` destination, `rsi` capacity, `rdx` response descriptor, `rcx` item kind (0 for message, 1 for function call) | Encoded byte length, `-22` for a missing descriptor or invalid choice, or `-28` for insufficient capacity |

Leave room for the trailing NUL, which is excluded from the returned length. Use the length when writing the HTTP body. Input decoding supports UTF-8 and JSON escapes, including surrogate pairs, and rejects embedded NULs. It extracts the requested field from a JSON body and does not validate unrelated fields.

Allocate `OPENRESPONSES_RESPONSE_SIZE` bytes for the descriptor. Use the `OPENRESPONSES_*` offsets in the header. Supply a sequence number unique within your service, UTF-8 model and text pointer/length pairs, and your model's input and output token counts. Set the tool pointer to zero for a text-only response. To add a function call, supply the tool name and its arguments JSON as pointer/length pairs. The codec escapes the arguments into the response's JSON string and emits a separate `call_id`. When generation reaches its output limit, use `openresponses_encode_incomplete` for the response and pass `2` as the item mode to `openresponses_encode_item`.

## Run the standalone example

```sh
as --fatal-warnings -I include examples/echo.s -o /tmp/openresponses-echo.o
ld -o /tmp/openresponses-echo /tmp/openresponses-echo.o
printf '%s' '{"model":"echo","input":"hello"}' | /tmp/openresponses-echo
```

Pass an argument to the example to include a sample function call. Run `asmr test` to build the archive and verify the codec in a freshly linked executable. Ouroboros uses the same header for its native `POST /v1/responses` route.
