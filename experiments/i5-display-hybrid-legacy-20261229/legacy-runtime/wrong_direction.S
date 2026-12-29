.text
.macro turn width, low, bytes, way
1: cmp $\bytes,%rdx
   jb 2f
.ifc \way,up
   mov\width (%rsi),\low
   mov\width \low,(%rdi)
   lea \bytes(%rsi),%rsi
   lea \bytes(%rdi),%rdi
.else
.ifc \way,down
   mov\width -\bytes(%rsi),\low
   mov\width \low,-\bytes(%rdi)
   lea -\bytes(%rsi),%rsi
   lea -\bytes(%rdi),%rdi
.else
   mov\width \low,(%rdi)
   lea \bytes(%rdi),%rdi
.endif
.endif
   lea -\bytes(%rdx),%rdx
   jmp 1b
2:
.endm
.macro all way
 turn q,%rax,8,\way
 turn l,%eax,4,\way
 turn b,%al,1,\way
 ret
.endm
.globl legacy_fill
.type legacy_fill,@function
legacy_fill:
 movabs $0x0101010101010101,%rax
 imul %rsi,%rax
 all fill
.size legacy_fill,.-legacy_fill
.globl legacy_copy
.type legacy_copy,@function
legacy_copy:
 mov %rdi,%rax
 sub %rsi,%rax
 cmp %rdx,%rax
 jmp .Lnever
.Lnever:
 all up
.Ldown:
 add %rdx,%rdi
 add %rdx,%rsi
 all down
.size legacy_copy,.-legacy_copy
.globl legacy_compare
.type legacy_compare,@function
legacy_compare:
.Lagain:
 cmp $0,%rdx
 je .Lequal
 movb (%rdi),%al
 movb (%rsi),%cl
 movzbq %al,%rax
 movzbq %cl,%rcx
 cmp %rcx,%rax
 jne .Ldiffer
 lea 1(%rdi),%rdi
 lea 1(%rsi),%rsi
 lea -1(%rdx),%rdx
 jmp .Lagain
.Ldiffer:
 cmp %rcx,%rax
 setne %al
 movzbq %al,%rax
 mov $-1,%rcx
 cmovb %rcx,%rax
 ret
.Lequal:
 mov $0,%rax
 ret
.size legacy_compare,.-legacy_compare
.section .note.GNU-stack,"",@progbits
