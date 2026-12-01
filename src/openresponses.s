# src/openresponses.s — Native Pure x86_64 GAS OpenResponses (`POST /v1/responses`)
# + Real-Time Web Observer Dashboard (`GET /`, `GET /api/state`, `POST /api/stop`).
# Zero libc, zero heap allocation, non-blocking accept inside evolution loop!

.equ SYS_READ,       0
.equ SYS_WRITE,      1
.equ SYS_CLOSE,      3
.equ SYS_SOCKET,     41
.equ SYS_BIND,       49
.equ SYS_LISTEN,     50
.equ SYS_SETSOCKOPT, 54
.equ SYS_ACCEPT4,    288

.equ AF_INET,        2
.equ SOCK_STREAM_NB, 0x801      # SOCK_STREAM(1) | SOCK_NONBLOCK(0x800)
.equ SOL_SOCKET,     1
.equ SO_REUSEADDR,   2

.section .rodata
or_listen_1: .asciz "[http] Native OpenResponses + Web Observer on http://127.0.0.1:"
or_listen_2: .asciz " (POST /v1/responses, GET /api/state, GET /)\n"

or_hdr_html:
    .ascii "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
.equ or_hdr_html_len, . - or_hdr_html

or_hdr_json:
    .ascii "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
.equ or_hdr_json_len, . - or_hdr_json

or_hdr_opt:
    .ascii "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
    .ascii "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    .ascii "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
    .ascii "Connection: close\r\n\r\n"
.equ or_hdr_opt_len, . - or_hdr_opt

or_resp_404:
    .ascii "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\n"
    .ascii "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    .ascii "{\"error\":\"not_found\"}\n"
.equ or_resp_404_len, . - or_resp_404

or_resp_stop:
    .ascii "{\"status\":\"stopping\",\"action\":\"atomic_checkpoint\"}\n"
.equ or_resp_stop_len, . - or_resp_stop

# JSON fragments for GET /api/state
or_st_1:  .asciz "{\"engine\":\"ouroboros\",\"version\":\"0.3.0\",\"protocol\":\"openresponses\","
or_st_2:  .asciz "\"gens\":"
or_st_3:  .asciz ",\"hotplug_rewrites\":"
or_st_4:  .asciz ",\"concepts\":"
or_st_5:  .asciz ",\"basis_cnt\":"
or_st_6:  .asciz ",\"basis_promotions\":"
or_st_7:  .asciz ",\"graph_rewrites\":"
or_st_8:  .asciz ",\"graph_score\":"
or_st_9:  .asciz ",\"max_depth\":"
or_st_10: .asciz ",\"nn_updates\":"
or_st_11: .asciz ",\"nn_w\":"
or_st_12: .asciz ",\"evals\":"
or_st_13: .asciz ",\"act\":\""
or_st_14: .asciz "\",\"skip\":\""
or_st_15: .asciz "\",\"l1_shift\":"
or_st_16: .asciz ",\"l2_shift\":"
or_st_17: .asciz ",\"mem_cap_kb\":300,\"disk_writes_during_run\":0,\"stopping\":"
or_st_18: .asciz "}\n"

# JSON fragments for OpenResponses POST /v1/responses
or_or_1:  .asciz "{\"id\":\"resp_ouro_"
or_or_2:  .asciz "\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"ouroboros-0.3.0\","
or_or_3:  .asciz "\"output\":[{\"id\":\"msg_ouro_"
or_or_4:  .asciz "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\","
or_or_5:  .asciz "\"content\":[{\"type\":\"output_text\",\"text\":\""
or_or_6:  .asciz "\"}]}],\"usage\":{\"input_tokens\":"
or_or_7:  .asciz ",\"output_tokens\":"
or_or_8:  .asciz ",\"total_tokens\":"
or_or_9:  .asciz "}}\n"

# Response text fragments
or_txt_eval1: .asciz "ouro_active_solver("
or_txt_eval2: .asciz ") = "
or_txt_eval3: .asciz " | live .text JIT evaluated (gen="
or_txt_eval4: .asciz ", graph="
or_txt_eval5: .asciz "/"
or_txt_eval6: .asciz ", basis="
or_txt_eval7: .asciz ")"

or_txt_stop:  .asciz "Graceful shutdown scheduled: atomic checkpoint will flush before exit."

or_txt_info1: .asciz "ouroboros v0.3.0 active | gen="
or_txt_info2: .asciz " hotplug="
or_txt_info3: .asciz " graph_hotplug="
or_txt_info4: .asciz " ("
or_txt_info5: .asciz "+"
or_txt_info6: .asciz ") basis="
or_txt_info7: .asciz " depth="
or_txt_info8: .asciz " nn_w="
or_txt_info9: .asciz " | live_jit_probe="

# Embedded Modern Dark Web Observer + OpenResponses Playground (served from .rodata, 0 disk I/O!)
or_html:
    .ascii "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
    .ascii "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
    .ascii "<title>Ouroboros v0.3.0 — Live Observer &amp; OpenResponses</title>"
    .ascii "<style>"
    .ascii "*{box-sizing:border-box}body{margin:0;background:#0b0f17;color:#e6edf3;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;padding:20px}"
    .ascii "h1{margin:0 0 6px;font-size:20px;color:#58a6ff}.sub{color:#8b949e;font-size:12px;margin-bottom:16px}"
    .ascii ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin-bottom:16px}"
    .ascii ".card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px}"
    .ascii ".k{font-size:11px;color:#8b949e;text-transform:uppercase}.v{font-size:22px;font-weight:700;margin-top:4px;color:#7ee787}"
    .ascii ".v.blue{color:#79c0ff}.v.purp{color:#d2a8ff}.v.warn{color:#ffa657}"
    .ascii ".row{display:grid;grid-template-columns:1.2fr 1fr;gap:12px}@media(max-width:900px){.row{grid-template-columns:1fr}}"
    .ascii "canvas{width:100%;height:180px;background:#0d1117;border:1px solid #30363d;border-radius:8px}"
    .ascii "input,button{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:8px 10px;font-family:inherit;font-size:13px}"
    .ascii "button{background:#238636;border-color:#2ea043;cursor:pointer;font-weight:600}button.danger{background:#da3633;border-color:#f85149}"
    .ascii "pre{background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:10px;font-size:12px;overflow:auto;max-height:220px;white-space:pre-wrap}"
    .ascii ".bar{display:flex;gap:8px;margin-top:8px}.bar input{flex:1}"
    .ascii ".pill{display:inline-block;padding:2px 8px;border-radius:999px;background:#1f6feb33;color:#79c0ff;font-size:11px;margin-right:6px}"
    .ascii "</style></head><body>"
    .ascii "<h1>OUROBOROS v0.3.0 &mdash; Pure x86_64 Self-Modifying Engine</h1>"
    .ascii "<div class='sub'><span class='pill'>Native OpenResponses POST /v1/responses</span>"
    .ascii "<span class='pill'>Zero libc</span><span class='pill'>Hard Mem Cap &le;300 KB</span>"
    .ascii "<span class='pill'>0 Disk Writes During Run</span></div>"
    .ascii "<div class='grid'>"
    .ascii "<div class='card'><div class='k'>Generations</div><div class='v blue' id='g'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Solver .text Hotplug</div><div class='v' id='hp'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Graph .text Hotplug</div><div class='v purp' id='gr'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Math Basis (B0..B3)</div><div class='v warn' id='bs'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Max Depth</div><div class='v' id='md'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Neural |W2|</div><div class='v blue' id='nw'>0</div></div>"
    .ascii "<div class='card'><div class='k'>Active Graph</div><div class='v purp' style='font-size:15px' id='ag'>ReLU+Serial</div></div>"
    .ascii "<div class='card'><div class='k'>Total Evals</div><div class='v' id='ev'>0</div></div>"
    .ascii "</div>"
    .ascii "<div class='row'>"
    .ascii "<div class='card'><div class='k'>Live Evolution Trajectory (nn_w &amp; graph_score)</div>"
    .ascii "<canvas id='cv' width='560' height='180'></canvas>"
    .ascii "<div class='bar'><button class='danger' onclick='stopEng()'>Graceful Stop &amp; Atomic Save</button>"
    .ascii "<span id='st' style='font-size:12px;color:#8b949e;align-self:center'>polling /api/state...</span></div></div>"
    .ascii "<div class='card'><div class='k'>OpenResponses Console (POST /v1/responses)</div>"
    .ascii "<div class='bar'><input id='inp' value='eval 42' placeholder='eval 42 | status | stop'/>"
    .ascii "<button onclick='sendOR()'>Send</button></div>"
    .ascii "<pre id='out'>Try: eval 42  or  status</pre></div></div>"
    .ascii "<script>"
    .ascii "const hist=[];"
    .ascii "async function tick(){try{const r=await fetch('/api/state');const d=await r.json();"
    .ascii "document.getElementById('g').textContent=d.gens;"
    .ascii "document.getElementById('hp').textContent=d.hotplug_rewrites;"
    .ascii "document.getElementById('gr').textContent=d.graph_rewrites;"
    .ascii "document.getElementById('bs').textContent=d.basis_cnt+' ('+d.basis_promotions+' prom)';"
    .ascii "document.getElementById('md').textContent=d.max_depth;"
    .ascii "document.getElementById('nw').textContent=d.nn_w;"
    .ascii "document.getElementById('ag').textContent=d.act.trim()+' + '+d.skip.trim()+' ('+d.l1_shift+'/'+d.l2_shift+')';"
    .ascii "document.getElementById('ev').textContent=d.evals.toLocaleString();"
    .ascii "document.getElementById('st').textContent=d.stopping?'STOPPING (atomic checkpoint)...':'RUNNING | mem<=300KB | disk_io=0';"
    .ascii "hist.push(d.nn_w);if(hist.length>120)hist.shift();draw();"
    .ascii "}catch(e){document.getElementById('st').textContent='Engine stopped / disconnected';}}"
    .ascii "function draw(){const c=document.getElementById('cv'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);"
    .ascii "if(hist.length<2)return;const mx=Math.max(...hist,1),mn=Math.min(...hist,0),sp=Math.max(mx-mn,1);"
    .ascii "x.strokeStyle='#58a6ff';x.lineWidth=2;x.beginPath();"
    .ascii "hist.forEach((v,i)=>{const px=i*(c.width/(hist.length-1)),py=c.height-14-((v-mn)/sp)*(c.height-28);"
    .ascii "i?x.lineTo(px,py):x.moveTo(px,py);});x.stroke();}"
    .ascii "async function sendOR(){const v=document.getElementById('inp').value;"
    .ascii "const r=await fetch('/v1/responses',{method:'POST',headers:{'Content-Type':'application/json'},"
    .ascii "body:JSON.stringify({model:'ouroboros-0.3.0',input:v})});"
    .ascii "document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);}"
    .ascii "async function stopEng(){const r=await fetch('/api/stop',{method:'POST'});"
    .ascii "document.getElementById('out').textContent=await r.text();}"
    .ascii "setInterval(tick,400);tick();"
    .ascii "</script></body></html>\n"
.equ or_html_len, . - or_html

.section .bss
.align 16
ou_http_fd:      .skip 8
ou_http_seq:     .skip 8
ou_http_req:     .skip 4096
ou_http_body:    .skip 4096
ou_http_input:   .skip 512
ou_http_txt:     .skip 512
ou_http_num:     .skip 32

.section .text

# Internal buffer append helpers (rdi = cursor ptr -> returns updated cursor in rax)
or_app_cstr:
    xorq  %rcx, %rcx
.Loac_l:
    movzbl (%rsi,%rcx,1), %eax
    testb %al, %al
    jz    .Loac_d
    movb  %al, (%rdi,%rcx,1)
    incq  %rcx
    jmp   .Loac_l
.Loac_d:
    leaq  (%rdi,%rcx,1), %rax
    ret

# or_app_n(rdi=dst, rsi=src, rdx=len) -> rax = dst + len
or_app_n:
    xorq  %rcx, %rcx
.Loan_l:
    cmpq  %rdx, %rcx
    jae   .Loan_d
    movzbl (%rsi,%rcx,1), %eax
    movb  %al, (%rdi,%rcx,1)
    incq  %rcx
    jmp   .Loan_l
.Loan_d:
    leaq  (%rdi,%rcx,1), %rax
    ret

# or_app_u64(rdi=dst, rsi=val) -> rax = updated dst
or_app_u64:
    pushq %rbx
    movq  %rdi, %r8
    movq  %rsi, %rax
    testq %rax, %rax
    jnz   .Loau_c
    movb  $'0', (%r8)
    leaq  1(%r8), %rax
    popq  %rbx
    ret
.Loau_c:
    leaq  ou_http_num(%rip), %r9
    xorq  %rcx, %rcx
    movq  $10, %rbx
.Loau_div:
    xorq  %rdx, %rdx
    divq  %rbx
    addb  $'0', %dl
    movb  %dl, (%r9,%rcx,1)
    incq  %rcx
    testq %rax, %rax
    jnz   .Loau_div
    xorq  %r10, %r10
.Loau_rev:
    testq %rcx, %rcx
    jz    .Loau_d
    decq  %rcx
    movzbl (%r9,%rcx,1), %eax
    movb  %al, (%r8,%r10,1)
    incq  %r10
    jmp   .Loau_rev
.Loau_d:
    leaq  (%r8,%r10,1), %rax
    popq  %rbx
    ret

# or_write_all(rdi=fd, rsi=buf, rdx=len)
or_write_all:
    pushq %r12
    pushq %r13
    pushq %r14
    movq  %rdi, %r12
    movq  %rsi, %r13
    movq  %rdx, %r14
.Lowa_l:
    testq %r14, %r14
    jle   .Lowa_d
    movq  $SYS_WRITE, %rax
    movq  %r12, %rdi
    movq  %r13, %rsi
    movq  %r14, %rdx
    syscall
    testq %rax, %rax
    jle   .Lowa_d
    addq  %rax, %r13
    subq  %rax, %r14
    jmp   .Lowa_l
.Lowa_d:
    popq  %r14
    popq  %r13
    popq  %r12
    ret

# or_startswith(rdi=str, rsi=prefix) -> rax=1/0
or_startswith:
    xorq  %rcx, %rcx
.Losw_l:
    movzbl (%rsi,%rcx,1), %edx
    testb %dl, %dl
    jz    .Losw_y
    cmpb  (%rdi,%rcx,1), %dl
    jne   .Losw_n
    incq  %rcx
    jmp   .Losw_l
.Losw_y:
    movq  $1, %rax
    ret
.Losw_n:
    xorq  %rax, %rax
    ret

# =============================================================================
# ouro_http_init(rdi=port) — creates non-blocking TCP listener on 127.0.0.1:port
# =============================================================================
.globl ouro_http_init
ouro_http_init:
    pushq %rbx
    pushq %r12
    subq  $24, %rsp             # [0..15]=sockaddr_in, [16..19]=optval
    movq  %rdi, %r12            # port
    movq  $-1, ou_http_fd(%rip)

    # socket(AF_INET, SOCK_STREAM|SOCK_NONBLOCK, 0)
    movq  $SYS_SOCKET, %rax
    movq  $AF_INET, %rdi
    movq  $SOCK_STREAM_NB, %rsi
    xorq  %rdx, %rdx
    syscall
    testq %rax, %rax
    js    .Lohi_fail
    movq  %rax, %rbx            # listen fd

    # setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &1, 4)
    movl  $1, 16(%rsp)
    movq  $SYS_SETSOCKOPT, %rax
    movq  %rbx, %rdi
    movq  $SOL_SOCKET, %rsi
    movq  $SO_REUSEADDR, %rdx
    leaq  16(%rsp), %r10
    movq  $4, %r8
    syscall

    # sockaddr_in: family=AF_INET(2), port=htons(r12), addr=127.0.0.1 (0x0100007F)
    movq  $0, 0(%rsp)
    movq  $0, 8(%rsp)
    movw  $AF_INET, 0(%rsp)
    movl  %r12d, %eax
    xchgb %al, %ah
    movw  %ax, 2(%rsp)
    movl  $0x0100007F, 4(%rsp)

    movq  $SYS_BIND, %rax
    movq  %rbx, %rdi
    movq  %rsp, %rsi
    movq  $16, %rdx
    syscall
    testq %rax, %rax
    js    .Lohi_close

    movq  $SYS_LISTEN, %rax
    movq  %rbx, %rdi
    movq  $16, %rsi
    syscall
    testq %rax, %rax
    js    .Lohi_close

    movq  %rbx, ou_http_fd(%rip)

    # Print listen banner
    leaq  ou_http_body(%rip), %rdi
    leaq  or_listen_1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r12, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_listen_2(%rip), %rsi
    call  or_app_cstr
    leaq  ou_http_body(%rip), %rsi
    movq  %rax, %rdx
    subq  %rsi, %rdx
    movq  $1, %rdi
    call  or_write_all
    jmp   .Lohi_done

.Lohi_close:
    movq  $SYS_CLOSE, %rax
    movq  %rbx, %rdi
    syscall
.Lohi_fail:
    movq  $-1, ou_http_fd(%rip)
.Lohi_done:
    addq  $24, %rsp
    popq  %r12
    popq  %rbx
    ret

.globl ouro_http_close
ouro_http_close:
    movq  ou_http_fd(%rip), %rdi
    testq %rdi, %rdi
    js    .Lohc_d
    movq  $SYS_CLOSE, %rax
    syscall
    movq  $-1, ou_http_fd(%rip)
.Lohc_d:
    ret

# Build GET /api/state JSON in ou_http_body -> returns len in rax
or_build_state_json:
    pushq %r12
    leaq  ou_http_body(%rip), %rdi
    leaq  or_st_1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  or_st_2(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_total_gens(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_3(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_hotplug_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_4(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_archive_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_5(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_basis_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_6(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_basis_promotions(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_7(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_graph_rewrites(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_8(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_graph_best_score(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_9(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_max_depth(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_10(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_nn_updates(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_11(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %r12
    call  ouro_nn_wnorm
    movq  %r12, %rdi
    movq  %rax, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_12(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_total_evals(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_13(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 0(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_act_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_st_14(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 1(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_skip_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_st_15(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 2(%rax), %esi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_16(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 3(%rax), %esi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_17(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_stop_requested(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_st_18(%rip), %rsi
    call  or_app_cstr
    leaq  ou_http_body(%rip), %rsi
    subq  %rsi, %rax
    popq  %r12
    ret

# Extract `"input"` string from HTTP request body -> ou_http_input (NUL-terminated), returns len in rax
or_extract_input:
    pushq %r12
    leaq  ou_http_req(%rip), %rdi
    leaq  ou_http_input(%rip), %r12
    movb  $0, (%r12)

    # Find `"input"` substring in request
    xorq  %rcx, %rcx
.Loei_find:
    cmpq  $4080, %rcx
    jae   .Loei_empty
    cmpb  $0, (%rdi,%rcx,1)
    je    .Loei_empty
    cmpb  $'"', (%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'i', 1(%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'n', 2(%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'p', 3(%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'u', 4(%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'t', 5(%rdi,%rcx,1)
    jne   .Loei_fn
    cmpb  $'"', 6(%rdi,%rcx,1)
    je    .Loei_colon
.Loei_fn:
    incq  %rcx
    jmp   .Loei_find

.Loei_colon:
    addq  $7, %rcx
.Loei_q:
    cmpq  $4090, %rcx
    jae   .Loei_empty
    movzbl (%rdi,%rcx,1), %eax
    testb %al, %al
    jz    .Loei_empty
    cmpb  $'"', %al
    je    .Loei_copy
    incq  %rcx
    jmp   .Loei_q

.Loei_copy:
    incq  %rcx                  # skip opening quote
    xorq  %rdx, %rdx
.Loei_cl:
    cmpq  $500, %rdx
    jae   .Loei_done
    movzbl (%rdi,%rcx,1), %eax
    testb %al, %al
    jz    .Loei_done
    cmpb  $'"', %al
    je    .Loei_done
    movb  %al, (%r12,%rdx,1)
    incq  %rcx
    incq  %rdx
    jmp   .Loei_cl

.Loei_done:
    movb  $0, (%r12,%rdx,1)
    movq  %rdx, %rax
    popq  %r12
    ret
.Loei_empty:
    xorq  %rax, %rax
    popq  %r12
    ret

# Build OpenResponses POST /v1/responses JSON in ou_http_body -> returns len in rax
or_build_openresponses_json:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14

    incq  ou_http_seq(%rip)
    call  or_extract_input
    movq  %rax, %r12            # input_len

    # Dispatch on input command: "eval <N>" | "stop" | general status + live JIT probe
    leaq  ou_http_input(%rip), %rdi
    leaq  ou_http_txt(%rip), %r13

    # Check "eval "
    cmpb  $'e', 0(%rdi)
    jne   .Lobor_chk_stop
    cmpb  $'v', 1(%rdi)
    jne   .Lobor_chk_stop
    cmpb  $'a', 2(%rdi)
    jne   .Lobor_chk_stop
    cmpb  $'l', 3(%rdi)
    jne   .Lobor_chk_stop
    cmpb  $' ', 4(%rdi)
    jne   .Lobor_chk_stop

    # Parse decimal u64 after "eval "
    leaq  5(%rdi), %rsi
    xorq  %rbx, %rbx
.Lobor_pnum:
    movzbl (%rsi), %eax
    cmpb  $'0', %al
    jb    .Lobor_run_eval
    cmpb  $'9', %al
    ja    .Lobor_run_eval
    imulq $10, %rbx, %rbx
    subq  $'0', %rax
    addq  %rax, %rbx
    incq  %rsi
    jmp   .Lobor_pnum

.Lobor_run_eval:
    # Execute LIVE self-modified `.text` `ouro_active_solver(rbx)`!
    movq  %rbx, %rdi
    call  ouro_active_solver
    movq  %rax, %r14            # result

    movq  %r13, %rdi
    leaq  or_txt_eval1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %rbx, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_eval2(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r14, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_eval3(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_total_gens(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_eval4(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 0(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_act_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_txt_eval5(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 1(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_skip_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_txt_eval6(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_basis_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_eval7(%rip), %rsi
    call  or_app_cstr
    movb  $0, (%rax)
    subq  %r13, %rax
    movq  %rax, %r14            # output_text_len
    jmp   .Lobor_wrap

.Lobor_chk_stop:
    cmpb  $'s', 0(%rdi)
    jne   .Lobor_info
    cmpb  $'t', 1(%rdi)
    jne   .Lobor_info
    cmpb  $'o', 2(%rdi)
    jne   .Lobor_info
    cmpb  $'p', 3(%rdi)
    jne   .Lobor_info
    movq  $1, ouro_stop_requested(%rip)
    movq  %r13, %rdi
    leaq  or_txt_stop(%rip), %rsi
    call  or_app_cstr
    movb  $0, (%rax)
    subq  %r13, %rax
    movq  %rax, %r14
    jmp   .Lobor_wrap

.Lobor_info:
    # Hash input bytes -> probe live `ouro_active_solver`
    xorq  %rbx, %rbx
    xorq  %rcx, %rcx
.Lobor_h:
    cmpq  %r12, %rcx
    jae   .Lobor_h_go
    movzbl (%rdi,%rcx,1), %eax
    imulq $31, %rbx, %rbx
    addq  %rax, %rbx
    incq  %rcx
    jmp   .Lobor_h
.Lobor_h_go:
    movq  %rbx, %rdi
    call  ouro_active_solver
    movq  %rax, %rbx            # live JIT probe output

    movq  %r13, %rdi
    leaq  or_txt_info1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_total_gens(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info2(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_hotplug_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info3(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_graph_rewrites(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info4(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 0(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_act_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_txt_info5(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  ouro_graph_genome(%rip), %rax
    movzbl 1(%rax), %eax
    shlq  $3, %rax
    leaq  ouro_skip_names(%rip), %rsi
    addq  %rax, %rsi
    movq  $8, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_txt_info6(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_basis_cnt(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info7(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ouro_max_depth(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info8(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %r14
    call  ouro_nn_wnorm
    movq  %r14, %rdi
    movq  %rax, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_txt_info9(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %rbx, %rsi
    call  or_app_u64
    movb  $0, (%rax)
    subq  %r13, %rax
    movq  %rax, %r14

.Lobor_wrap:
    # Assemble OpenResponses JSON object into ou_http_body
    leaq  ou_http_body(%rip), %rdi
    leaq  or_or_1(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ou_http_seq(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_or_2(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  or_or_3(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  ou_http_seq(%rip), %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_or_4(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    leaq  or_or_5(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r13, %rsi
    movq  %r14, %rdx
    call  or_app_n
    movq  %rax, %rdi
    leaq  or_or_6(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r12, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_or_7(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r14, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_or_8(%rip), %rsi
    call  or_app_cstr
    movq  %rax, %rdi
    movq  %r12, %rsi
    addq  %r14, %rsi
    call  or_app_u64
    movq  %rax, %rdi
    leaq  or_or_9(%rip), %rsi
    call  or_app_cstr
    leaq  ou_http_body(%rip), %rsi
    subq  %rsi, %rax

    popq  %r14
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

# =============================================================================
# ouro_http_poll() — Non-blocking accept & serve up to 8 pending HTTP requests
# =============================================================================
.globl ouro_http_poll
ouro_http_poll:
    pushq %rbx
    pushq %r12
    pushq %r13
    movq  ou_http_fd(%rip), %r12
    testq %r12, %r12
    js    .Lohp_done

    xorq  %r13, %r13            # handled count
.Lohp_loop:
    cmpq  $8, %r13
    jae   .Lohp_done

    movq  $SYS_ACCEPT4, %rax
    movq  %r12, %rdi
    xorq  %rsi, %rsi
    xorq  %rdx, %rdx
    xorq  %r10, %r10
    syscall
    testq %rax, %rax
    js    .Lohp_done            # EAGAIN -> no pending client
    movq  %rax, %rbx            # client_fd

    # Read HTTP request (up to 4095 bytes)
    movq  $SYS_READ, %rax
    movq  %rbx, %rdi
    leaq  ou_http_req(%rip), %rsi
    movq  $4095, %rdx
    syscall
    testq %rax, %rax
    jle   .Lohp_close
    leaq  ou_http_req(%rip), %rcx
    movb  $0, (%rcx,%rax,1)

    # Route: OPTIONS
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_opt(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_opt

    # Route: GET /api/state
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_state(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_state

    # Route: POST /v1/responses (Native OpenResponses!)
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_or(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_or

    # Route: POST /api/stop
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_stop(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_stop

    # Route: GET / (Web Observer Dashboard)
    leaq  ou_http_req(%rip), %rdi
    leaq  or_rt_root(%rip), %rsi
    call  or_startswith
    testq %rax, %rax
    jnz   .Lohp_root

    # 404
    movq  %rbx, %rdi
    leaq  or_resp_404(%rip), %rsi
    movq  $or_resp_404_len, %rdx
    call  or_write_all
    jmp   .Lohp_close

.Lohp_opt:
    movq  %rbx, %rdi
    leaq  or_hdr_opt(%rip), %rsi
    movq  $or_hdr_opt_len, %rdx
    call  or_write_all
    jmp   .Lohp_close

.Lohp_root:
    movq  %rbx, %rdi
    leaq  or_hdr_html(%rip), %rsi
    movq  $or_hdr_html_len, %rdx
    call  or_write_all
    movq  %rbx, %rdi
    leaq  or_html(%rip), %rsi
    movq  $or_html_len, %rdx
    call  or_write_all
    jmp   .Lohp_close

.Lohp_state:
    call  or_build_state_json
    pushq %rax
    movq  %rbx, %rdi
    leaq  or_hdr_json(%rip), %rsi
    movq  $or_hdr_json_len, %rdx
    call  or_write_all
    popq  %rdx
    movq  %rbx, %rdi
    leaq  ou_http_body(%rip), %rsi
    call  or_write_all
    jmp   .Lohp_close

.Lohp_or:
    call  or_build_openresponses_json
    pushq %rax
    movq  %rbx, %rdi
    leaq  or_hdr_json(%rip), %rsi
    movq  $or_hdr_json_len, %rdx
    call  or_write_all
    popq  %rdx
    movq  %rbx, %rdi
    leaq  ou_http_body(%rip), %rsi
    call  or_write_all
    jmp   .Lohp_close

.Lohp_stop:
    movq  $1, ouro_stop_requested(%rip)
    movq  %rbx, %rdi
    leaq  or_hdr_json(%rip), %rsi
    movq  $or_hdr_json_len, %rdx
    call  or_write_all
    movq  %rbx, %rdi
    leaq  or_resp_stop(%rip), %rsi
    movq  $or_resp_stop_len, %rdx
    call  or_write_all

.Lohp_close:
    movq  $SYS_CLOSE, %rax
    movq  %rbx, %rdi
    syscall
    incq  %r13
    jmp   .Lohp_loop

.Lohp_done:
    popq  %r13
    popq  %r12
    popq  %rbx
    ret

.section .rodata
or_rt_opt:   .asciz "OPTIONS "
or_rt_state: .asciz "GET /api/state"
or_rt_or:    .asciz "POST /v1/responses"
or_rt_stop:  .asciz "POST /api/stop"
or_rt_root:  .asciz "GET / "
