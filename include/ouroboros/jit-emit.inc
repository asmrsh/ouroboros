.ifndef .Louro_jit_emit_inc
.equ .Louro_jit_emit_inc, 1

# Emit literal opcode bytes through jit_emit_u8. The buffer must survive each call.
.macro ouro_emit_u8s buffer, bytes:vararg
    .irp byte, \bytes
        movq  \buffer, %rdi
        movq  $\byte, %rsi
        call  jit_emit_u8
    .endr
.endm

.endif
