; Durable, model-bound snapshots of the validated sparse readout.
bits 64
default rel
%include "constants.inc"
%include "ouroboros/transformer-live.inc"

%define SYS_flock 73
%define SYS_fsync 74
%define SYS_getpid 39
%define SYS_unlinkat 263
%define SYS_renameat 264
%define O_CLOEXEC 0x80000
%define O_NOFOLLOW 0x20000
%define O_DIRECTORY 0x10000
%define O_NONBLOCK 0x800
%define O_CREAT 0x40
%define O_EXCL 0x80
%define HEADER_BYTES 40
%define FEEDBACK_BYTES (16 + FEEDBACK_TABLE_BYTES)
%define FILE_BYTES (HEADER_BYTES + LIVE_ROWS * (8 + LIVE_ROW_BYTES) + FEEDBACK_BYTES)
%define MAGIC_V1 0x314556494c52554f     ; OURLIVE1, two edits per generation
%define MAGIC_V2 0x324556494c52554f     ; OURLIVE2, explicit edit count
%define MAGIC_V3 0x334556494c52554f     ; OURLIVE3, explicit edit count and guard feedback
%define MAGIC_V4 0x344556494c52554f     ; OURLIVE4, predecessor-keyed rows
%define MAGIC_V5 0x354556494c52554f     ; OURLIVE5, variable-distance anchors
%define MAGIC_V6 0x364556494c52554f     ; OURLIVE6, recipe-level feedback
%define MAGIC_V7 0x374556494c52554f     ; OURLIVE7, objective-keyed rows and feedback
%define MAGIC_V8 0x384556494c52554f     ; OURLIVE8, feedback scoped by protection count
%define MAGIC_V9 0x394556494c52554f     ; OURLIVE9, activation-gated positions

extern g_ctx, ouro_transformer_live_state
extern ouro_transformer_live_feedback_updates, ouro_transformer_live_feedback_cursor
extern ouro_transformer_live_feedback_table
global ouro_transformer_live_state_load, ouro_transformer_live_state_save
global ouro_transformer_live_persistence_error

section .rodata
hex_digits: db "0123456789abcdef"
sync_warning: db "Readout state was renamed but its directory could not be synced.", 10
sync_warning_len equ $ - sync_warning
write_warning: db "Readout state update discarded: cannot write state file.", 10
write_warning_len equ $ - write_warning
feedback_max: dd FEEDBACK_CEILING
feedback_min: dd FEEDBACK_FLOOR

section .bss
alignb 8
state_dir: resq 1
state_lock: resq 1
base_crc: resd 1
base_crc_known: resd 1
image_feedback_mode: resd 1          ; 0 none, 1 feedback, 2 immediate, 3 variable, 4 recipes, 5 objectives, 6 contexts
alignb 8
ouro_transformer_live_persistence_error: resq 1
parent_path: resb 4096
state_name: resb 256
lock_name: resb 256
temp_name: resb 256
alignb 16
image: resb FILE_BYTES
scratch: resb STAT_SIZE

section .text

; rdi/rsi: destination keys and padded weights. Returns generation and row
; count in rax/rdx, total row edits in rcx. Generation zero can hold feedback;
; -1 on error.
ouro_transformer_live_state_load:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov eax, 1
    cpuid
    bt ecx, 20                       ; CRC32C
    jnc .error
    call lock_state_path
    test eax, eax
    js .error
    mov eax, SYS_openat
    mov rdi, [state_dir]
    lea rsi, [state_name]
    mov edx, O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
    syscall
    cmp rax, -2
    je .empty
    test rax, rax
    js .error
    mov rbx, rax
    mov rdi, rbx
    call stat_regular
    test eax, eax
    js .close_error
    mov r15, [scratch + STAT_ST_SIZE]
    cmp r15, HEADER_BYTES
    jb .close_error
    cmp r15, FILE_BYTES
    ja .close_error
    mov rdi, rbx
    lea rsi, [image]
    mov rdx, r15
    call read_image
    test eax, eax
    js .close_error
    ; Reject concurrent non-cooperating writes that appended to the file.
    mov eax, SYS_read
    mov rdi, rbx
    lea rsi, [scratch]
    mov edx, 1
    syscall
    test rax, rax
    jnz .close_error
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    mov dword [image_feedback_mode], 0
    mov rax, MAGIC_V1
    cmp [image], rax
    je .header
    mov rax, MAGIC_V2
    cmp [image], rax
    je .header
    mov rax, MAGIC_V3
    cmp [image], rax
    jne .try_v4
    mov dword [image_feedback_mode], 1
    jmp .header
.try_v4:
    mov rax, MAGIC_V4
    cmp [image], rax
    jne .try_v5
    mov dword [image_feedback_mode], 2
    jmp .header
.try_v5:
    mov rax, MAGIC_V5
    cmp [image], rax
    jne .try_v6
    mov dword [image_feedback_mode], 3
    jmp .header
.try_v6:
    mov rax, MAGIC_V6
    cmp [image], rax
    jne .try_v7
    mov dword [image_feedback_mode], 4
    jmp .header
.try_v7:
    mov rax, MAGIC_V7
    cmp [image], rax
    jne .try_v8
    mov dword [image_feedback_mode], 5
    jmp .header
.try_v8:
    mov rax, MAGIC_V8
    cmp [image], rax
    jne .try_v9
    mov dword [image_feedback_mode], 6
    jmp .header
.try_v9:
    mov rax, MAGIC_V9
    cmp [image], rax
    jne .error
    mov dword [image_feedback_mode], 7
.header:
    mov rax, [g_ctx + CTX_MMAP_SIZE]
    cmp [image + 8], rax
    jne .error
    mov eax, [g_ctx + CTX_DIM]
    cmp [image + 20], eax
    jne .error
    mov r14d, [image + 24]
    cmp r14d, LIVE_ROWS
    ja .error
    mov ebx, [image + 28]
    cmp ebx, LIVE_STATE_UPDATE_LIMIT
    ja .error
    lea ecx, [rbx + rbx]
    mov rdx, MAGIC_V1
    cmp [image], rdx
    jne .explicit_count
    cmp dword [image + 36], 0
    jne .error
    jmp .check_rows
.explicit_count:
    mov edx, [image + 36]
    cmp edx, ebx
    jb .error
    cmp edx, ecx
    ja .error
    mov ecx, edx
.check_rows:
    cmp r14d, ecx
    ja .error
    test ebx, ebx
    jz .feedback_only
    test r14d, r14d
    jz .error
    jmp .length
.feedback_only:
    cmp dword [image_feedback_mode], 4
    jae .length
    mov rdx, MAGIC_V3
    cmp [image], rdx
    jne .error
.length:
    lea eax, [rax * 4 + 8]
    imul rax, r14
    add rax, HEADER_BYTES
    cmp dword [image_feedback_mode], 0
    je .check_length
    add rax, FEEDBACK_BYTES
.check_length:
    cmp rax, r15
    jne .error
    mov r8d, [image + 32]
    mov dword [image + 32], 0
    lea rdi, [image]
    mov rsi, r15
    call checksum
    cmp eax, r8d
    jne .error
    call model_checksum
    cmp eax, [image + 16]
    jne .error
    lea rsi, [image + HEADER_BYTES]
    xor r15d, r15d
    test r14, r14
    jz .read_feedback
.row:
    lodsq
    mov rdx, rax
    shr rdx, 32
    test edx, LIVE_GATE_TAG
    jnz .gated_row
    test edx, LIVE_DOUBLE_COUNT_TAG
    jz .row_scope
    cmp dword [image_feedback_mode], 5
    jb .error
    and edx, ~LIVE_DOUBLE_COUNT_TAG
.row_scope:
    test edx, LIVE_PREVIOUS_TAG
    jnz .previous_key
    sub edx, LIVE_EXACT_TAG
    cmp edx, LIVE_STEPS
    jae .error
    jmp .target_key
.previous_key:
    cmp dword [image_feedback_mode], 2
    jb .error
    sub edx, LIVE_EXACT_TAG | LIVE_PREVIOUS_TAG
    mov ecx, edx
    shr ecx, LIVE_ANCHOR_SHIFT
    jz .anchor_token
    cmp dword [image_feedback_mode], 3
    jb .error
    cmp ecx, LIVE_ANCHOR_MAX
    jae .error
.anchor_token:
    and edx, LIVE_ANCHOR_TOKEN_MASK
    cmp edx, TOK_ENDOFTEXT
    jae .error
    jmp .target_key
.gated_row:
    cmp dword [image_feedback_mode], 7
    jb .error
    mov ecx, edx
    and ecx, ~LIVE_GATE_FIELDS
    cmp ecx, LIVE_EXACT_TAG | LIVE_DOUBLE_COUNT_TAG | LIVE_GATE_TAG
    jne .error
    test edx, LIVE_GATE_THRESHOLD_MASK
    jz .error
    and edx, LIVE_GATE_GAIN_MASK
    cmp edx, 1 << LIVE_GATE_GAIN_SHIFT
    jb .error
    cmp edx, 48 << LIVE_GATE_GAIN_SHIFT
    ja .error
.target_key:
    cmp eax, TOK_ENDOFTEXT
    jb .unique
    ; Special targets may only be an actual EOS.
    cmp eax, [g_ctx + CTX_EOS_1]
    je .unique
    cmp eax, [g_ctx + CTX_EOS_2]
    jne .error
.unique:
    xor ecx, ecx
.seen:
    cmp rcx, r15
    jae .copy
    cmp [r12 + rcx * 8], rax
    je .error
    inc rcx
    jmp .seen
.copy:
    mov [r12 + r15 * 8], rax
    mov rdi, r13
    mov ecx, [g_ctx + CTX_DIM]
.weight:
    lodsd
    mov edx, eax
    and edx, 0x7f800000
    cmp edx, 0x7f800000
    je .error
    stosd
    dec ecx
    jnz .weight
    add r13, LIVE_ROW_BYTES
    inc r15
    cmp r15, r14
    jb .row
.read_feedback:
    cmp dword [image_feedback_mode], 0
    je .loaded
    mov rdi, rsi
    call load_feedback
    test eax, eax
    js .error
.loaded:
    mov rax, rbx
    mov rdx, r14
    mov rcx, MAGIC_V1
    cmp [image], rcx
    lea ecx, [rbx + rbx]
    cmovne ecx, [image + 36]
    jmp .return
.close_error:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.error:
    mov rax, -1
    jmp .return
.empty:
    xor eax, eax
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi/rsi: keys and padded weights, rdx: rows, rcx: generation, r8: row edits.
; Rename commits the file. A directory sync failure is reported separately.
ouro_transformer_live_state_save:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov r15, rcx
    mov dword [image + 32], 0
    mov [image + 36], r8d
    call model_checksum
    mov [image + 16], eax
    mov dword [image_feedback_mode], 0
    xor r8d, r8d
    cmp qword [ouro_transformer_live_feedback_updates], 0
    je .check_objective_rows
    lea rcx, [ouro_transformer_live_feedback_table]
    lea rdx, [rcx + FEEDBACK_TABLE_BYTES]
.check_recipes:
    mov eax, [rcx + 4]
    or r8d, eax
    test eax, GRAPH_FEEDBACK_TAG
    jz .next_feedback
    test eax, GRAPH_GATE_KEY
    jnz .gates
.next_feedback:
    add rcx, FEEDBACK_ENTRY_BYTES
    cmp rcx, rdx
    jb .check_recipes
.check_objective_rows:
    xor ecx, ecx
.objective_row:
    cmp rcx, r14
    jae .legacy_recipes
    mov eax, [r12 + rcx * 8 + 4]
    test eax, LIVE_GATE_TAG
    jnz .gates
    and eax, LIVE_DOUBLE_COUNT_TAG
    or r8d, eax
    inc rcx
    jmp .objective_row
.legacy_recipes:
    test r8d, GRAPH_CONTEXT_MASK
    jnz .context
    test r8d, LIVE_DOUBLE_COUNT_TAG
    jnz .objectives
    test r8d, GRAPH_FEEDBACK_TAG
    jnz .recipes
.row_scope:
    xor ecx, ecx
.check_scope:
    cmp rcx, r14
    jae .scope
    mov edx, [r12 + rcx * 8 + 4]
    test edx, LIVE_PREVIOUS_TAG
    jz .next_key
    and edx, ~(LIVE_EXACT_TAG | LIVE_PREVIOUS_TAG)
    shr edx, LIVE_ANCHOR_SHIFT
    jnz .variable
    mov dword [image_feedback_mode], 2
.next_key:
    inc rcx
    jmp .check_scope
.variable:
    mov dword [image_feedback_mode], 3
    mov rax, MAGIC_V5
    jmp .header
.recipes:
    mov dword [image_feedback_mode], 4
    mov rax, MAGIC_V6
    jmp .header
.objectives:
    mov dword [image_feedback_mode], 5
    mov rax, MAGIC_V7
    jmp .header
.context:
    mov dword [image_feedback_mode], 6
    mov rax, MAGIC_V8
    jmp .header
.gates:
    mov dword [image_feedback_mode], 7
    mov rax, MAGIC_V9
    jmp .header
.scope:
    cmp dword [image_feedback_mode], 2
    jne .legacy
    mov rax, MAGIC_V4
    jmp .header
.legacy:
    mov rax, MAGIC_V3
    cmp qword [ouro_transformer_live_feedback_updates], 0
    je .without_feedback
    mov dword [image_feedback_mode], 1
    jmp .header
.without_feedback:
    mov rax, MAGIC_V2
    lea ecx, [r15 + r15]
    cmp ecx, [image + 36]
    jne .header
    mov dword [image + 36], 0        ; keep compatibility for paired edits
    mov rax, MAGIC_V1
.header:
    mov [image], rax
    mov rax, [g_ctx + CTX_MMAP_SIZE]
    mov [image + 8], rax
    mov eax, [g_ctx + CTX_DIM]
    mov [image + 20], eax
    mov [image + 24], r14d
    mov [image + 28], r15d
    lea rdi, [image + HEADER_BYTES]
    xor ebx, ebx
    test r14, r14
    jz .feedback
.pack:
    mov rax, [r12 + rbx * 8]
    stosq
    mov rsi, r13
    mov ecx, [g_ctx + CTX_DIM]
    rep movsd
    add r13, LIVE_ROW_BYTES
    inc rbx
    cmp rbx, r14
    jb .pack
.feedback:
    cmp dword [image_feedback_mode], 0
    je .seal
    mov rax, [ouro_transformer_live_feedback_updates]
    stosq
    mov eax, [ouro_transformer_live_feedback_cursor]
    stosq                            ; cursor plus a reserved zero dword
    lea rsi, [ouro_transformer_live_feedback_table]
    mov ecx, FEEDBACK_TABLE_BYTES / 8
    rep movsq
.seal:
    lea rax, [image]
    sub rdi, rax
    mov r14, rdi
    mov rsi, rdi
    mov rdi, rax
    call checksum
    mov [image + 32], eax

    mov eax, SYS_openat
    mov rdi, [state_dir]
    lea rsi, [temp_name]
    mov edx, O_CLOEXEC | O_NOFOLLOW | O_CREAT | O_EXCL | 1
    mov r10d, 0o600
    syscall
    test rax, rax
    js .failed
    mov rbx, rax
    mov rdi, rbx
    lea rsi, [image]
    mov rdx, r14
    call write_image
    test eax, eax
    js .close_failed
    mov rdi, rbx
    call sync_fd
    test rax, rax
    js .close_failed
    mov eax, SYS_close
    mov rdi, rbx
    syscall
    test rax, rax
    js .unlink
    mov eax, SYS_renameat
    mov rdi, [state_dir]
    lea rsi, [temp_name]
    mov rdx, rdi
    lea r10, [state_name]
    syscall
    test rax, rax
    js .unlink
    mov rdi, [state_dir]
    call sync_fd
    test rax, rax
    jns .saved
    inc qword [ouro_transformer_live_persistence_error]
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [sync_warning]
    mov edx, sync_warning_len
    syscall
.saved:
    xor eax, eax
    jmp .return
.close_failed:
    mov eax, SYS_close
    mov rdi, rbx
    syscall
.unlink:
    mov eax, SYS_unlinkat
    mov rdi, [state_dir]
    lea rsi, [temp_name]
    xor edx, edx
    syscall
.failed:
    inc qword [ouro_transformer_live_persistence_error]
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [write_warning]
    mov edx, write_warning_len
    syscall
    mov eax, -1
.return:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; rdi points to a CRC-checked trailer. Validate before exposing any policy.
load_feedback:
    cmp qword [rdi], 0
    js .bad
    jne .cursor
    cmp dword [image_feedback_mode], 2
    jb .bad
.cursor:
    cmp qword [rdi + 8], FEEDBACK_SLOTS
    jae .bad
    lea rsi, [rdi + 16]
    mov r9, rsi
    lea r10, [rsi + FEEDBACK_TABLE_BYTES]
.slot:
    mov rax, [rsi]
    mov rdx, [rsi + 8]
    test rax, rax
    jnz .defined
    or rdx, [rsi + 16]
    or rdx, [rsi + 24]
    jnz .bad
    jmp .next
.defined:
    bt rax, 60
    jnc .compare_keys
    cmp dword [image_feedback_mode], 5
    jb .bad
.compare_keys:
    cmp eax, edx
    je .bad
    mov rcx, rax
    xor rcx, rdx
    shr rcx, 32
    bt rax, 61
    jc .recipe
    test rcx, rcx
    jnz .bad                         ; teacher and wrong token share a position
    mov rcx, rax
    shr rcx, 32
    and ecx, ~LIVE_DOUBLE_COUNT_TAG
    sub ecx, LIVE_EXACT_TAG
.position:
    cmp ecx, LIVE_STEPS
    jae .bad
.tokens:
    cmp eax, [g_ctx + CTX_VOCAB_SIZE]
    jae .bad
    cmp edx, [g_ctx + CTX_VOCAB_SIZE]
    jae .bad
    cmp dword [rsi + 16], 0          ; abstention never creates a candidate
    jne .bad
    mov rcx, r9
.duplicate:
    cmp rcx, rsi
    jae .scores
    cmp [rcx], rax
    jne .different
    cmp [rcx + 8], rdx
    je .bad
.different:
    add rcx, FEEDBACK_ENTRY_BYTES
    jmp .duplicate
.recipe:
    cmp dword [image_feedback_mode], 4
    jb .bad
    test ecx, ~(GRAPH_RECIPE_MASK | GRAPH_CONTEXT_MASK | GRAPH_GATE_KEY)
    jnz .bad
    test ecx, GRAPH_GATE_KEY
    jz .recipe_context
    cmp dword [image_feedback_mode], 7
    jb .bad
    test ecx, GRAPH_CONTEXT_MASK
    jz .bad
.recipe_context:
    and ecx, GRAPH_CONTEXT_MASK
    jz .recipe_position
    cmp dword [image_feedback_mode], 6
    jb .bad
    bt rax, 60
    jnc .bad
    shr ecx, GRAPH_CONTEXT_SHIFT
    cmp ecx, 2
    jb .bad
    cmp ecx, LIVE_PROTECTION_LIMIT
    ja .bad
.recipe_position:
    mov rcx, rdx
    shr rcx, 32
    and ecx, ~LIVE_DOUBLE_COUNT_TAG
    sub ecx, LIVE_EXACT_TAG | GRAPH_FEEDBACK_TAG
    cmp ecx, LIVE_STEPS
    jae .bad
    test dword [rsi + 4], GRAPH_CONTEXT_MASK
    jz .recipe_distance
    test ecx, ecx
    jnz .bad
.recipe_distance:
    mov r8d, ecx
    mov r11d, LIVE_ANCHOR_MAX
    cmp r8d, r11d
    cmova r8d, r11d
    shr rax, 32 + GRAPH_RECIPE_SHIFT
    and eax, 0x7f
    cmp eax, 99
    jae .bad                         ; 99 is abstention, never a trial
    xor edx, edx
    mov ecx, 10
    div ecx
    cmp eax, 9
    je .check_second
    cmp eax, r8d
    ja .bad
.check_second:
    cmp edx, 9
    je .slots
    cmp edx, r8d
    ja .bad
.slots:
    cmp qword [rsi + 24], 0
    jne .bad
    mov rax, [rsi]
    mov rdx, [rsi + 8]
    jmp .tokens
.scores:
    mov ecx, 1
.score:
    movss xmm0, [rsi + rcx * 4 + 16]
    ucomiss xmm0, [feedback_min]
    jb .bad                          ; unordered is rejected as well
    ucomiss xmm0, [feedback_max]
    ja .bad
    inc ecx
    cmp ecx, 4
    jb .score
.next:
    add rsi, FEEDBACK_ENTRY_BYTES
    cmp rsi, r10
    jb .slot
    mov rax, [rdi]
    mov [ouro_transformer_live_feedback_updates], rax
    mov eax, [rdi + 8]
    mov [ouro_transformer_live_feedback_cursor], eax
    mov rsi, r9
    lea rdi, [ouro_transformer_live_feedback_table]
    mov ecx, FEEDBACK_TABLE_BYTES / 8
    rep movsq
    xor eax, eax
    ret
.bad:
    mov eax, -1
    ret

; Resolve one directory once, and hold the sibling lock until process exit.
lock_state_path:
    push rbx
    mov rsi, [ouro_transformer_live_state]
    lea rdi, [parent_path]
    mov ecx, 4095
    mov r8, rsi
    xor r9d, r9d
.path:
    lodsb
    stosb
    test al, al
    jz .base
    cmp al, '/'
    jne .advance
    mov r8, rsi
    mov r9, rdi
.advance:
    dec ecx
    jnz .path
    jmp .failed
.base:
    sub rsi, r8
    cmp rsi, 2
    jb .failed
    cmp rsi, 240
    ja .failed
    mov rbx, rsi
    test r9, r9
    jz .cwd
    mov byte [r9], 0
    jmp .names
.cwd:
    mov word [parent_path], '.'
.names:
    mov rsi, r8
    lea rdi, [state_name]
    mov rcx, rbx
    rep movsb
    lea rsi, [state_name]
    lea rdi, [lock_name]
    lea rcx, [rbx - 1]
    rep movsb
    mov dword [rdi], '.loc'
    mov word [rdi + 4], 'k'
    lea rsi, [state_name]
    lea rdi, [temp_name]
    lea rcx, [rbx - 1]
    rep movsb
    mov dword [rdi], '.tmp'
    mov byte [rdi + 4], '.'
    lea r8, [rdi + 5]
    mov eax, SYS_getpid
    syscall
    lea rsi, [hex_digits]
    mov ecx, 8
.pid:
    mov edx, eax
    and edx, 15
    mov dl, [rsi + rdx]
    mov [r8 + rcx - 1], dl
    shr eax, 4
    dec ecx
    jnz .pid
    mov byte [r8 + 8], 0
    mov eax, SYS_openat
    mov edi, AT_FDCWD
    lea rsi, [parent_path]
    mov edx, O_DIRECTORY | O_CLOEXEC
    syscall
    test rax, rax
    js .failed
    mov [state_dir], rax
    mov rdi, rax
    mov eax, SYS_openat
    lea rsi, [lock_name]
    mov edx, O_CLOEXEC | O_CREAT | O_NOFOLLOW | O_NONBLOCK | 2
    mov r10d, 0o600
    syscall
    test rax, rax
    js .failed
    mov [state_lock], rax
    mov rdi, rax
    call stat_regular
    test eax, eax
    js .failed
    mov eax, SYS_flock
    mov rdi, [state_lock]
    mov esi, 6                       ; LOCK_EX | LOCK_NB
    syscall
    test rax, rax
    js .failed
    xor eax, eax
    pop rbx
    ret
.failed:
    mov eax, -1
    pop rbx
    ret

stat_regular:
    mov eax, SYS_fstat
    lea rsi, [scratch]
    syscall
    test rax, rax
    js .return
    mov eax, [scratch + 24]
    and eax, 0o170000
    cmp eax, 0o100000
    jne .bad
    xor eax, eax
.return:
    ret
.bad:
    mov eax, -1
    ret

model_checksum:
    cmp dword [base_crc_known], 0
    jne .known
    mov rdi, [g_ctx + CTX_MMAP_BASE]
    mov rsi, [g_ctx + CTX_MMAP_SIZE]
    sub rsp, 8
    call checksum
    add rsp, 8
    mov [base_crc], eax
    mov dword [base_crc_known], 1
.known:
    mov eax, [base_crc]
    ret

; CRC32C over a byte span, excluding caller state.
checksum:
    mov eax, -1
    cmp rsi, 8
    jb .tail
.word:
    crc32 rax, qword [rdi]
    add rdi, 8
    sub rsi, 8
    cmp rsi, 8
    jae .word
.tail:
    test rsi, rsi
    jz .done
.byte:
    crc32 eax, byte [rdi]
    inc rdi
    dec rsi
    jnz .byte
.done:
    not eax
    ret

read_image:
    mov r8d, SYS_read
    jmp transfer
write_image:
    mov r8d, SYS_write
transfer:
    mov eax, r8d
    syscall
    cmp rax, -4
    je transfer
    test rax, rax
    jle .failed
    add rsi, rax
    sub rdx, rax
    jnz transfer
    xor eax, eax
    ret
.failed:
    mov eax, -1
    ret

sync_fd:
    mov eax, SYS_fsync
    syscall
    cmp rax, -4
    je sync_fd
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
