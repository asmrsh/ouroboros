.ifndef OURO_MIND_COPY_INC
.equ OURO_MIND_COPY_INC, 1

# Copy a named array of 32-bit words with DF clear.
.macro mind_copy_words source, destination, words=MIND_HEAD_WORDS
    leaq  \source(%rip), %rsi
    leaq  \destination(%rip), %rdi
    movl  $\words, %ecx
    rep movsl
.endm

.endif
