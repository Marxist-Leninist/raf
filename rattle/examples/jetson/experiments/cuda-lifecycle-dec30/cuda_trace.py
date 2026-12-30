# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline CUDA private-context lifecycle trace contract. No driver calls."""
U64=(1<<64)-1
MAX_BYTES=1<<30
MAX_EVENTS=10000

class Reject(ValueError):
    pass

def require(p, why):
    if not p:
        raise Reject(why)

def nat(x, limit=U64):
    require(type(x) is int and 0<=x<=limit, "invalid integer")
    return x

def ident(x):
    return nat(x, (1<<31)-1)

def check_trace(events):
    require(type(events) is list and len(events)<=MAX_EVENTS,"invalid trace")
    # Logically unique generation IDs (not CUDA handle/pointer values).
    contexts, streams, buffers, stacks, seen = {}, {}, {}, {}, set()
    def fresh(i):
        require(i not in seen, "reused generation")
        seen.add(i)
    def current(t,c):
        require(stacks.get(t,[]) and stacks[t][-1]==c,"wrong current context")
    def ctx(c):
        require(c in contexts,"unknown context")
        return contexts[c]
    def res(table,i,c):
        require(i in table and table[i][0]==c,"foreign or stale resource")
        return table[i]
    def live_bytes(c):
        return sum(b[2] for b in buffers.values() if b[0]==c)
    schema={
      "create":("thread","context","device"), "push":("thread","context"),
      "pop":("thread","context"), "destroy":("thread","context"),
      "alloc":("thread","context","buffer","address","size"),
      "free":("thread","context","buffer"),
      "stream_create":("thread","context","stream"),
      "stream_destroy":("thread","context","stream"),
      "submit":("thread","context","stream","ranges"),
      "sync":("thread","context","stream")}
    for n,e in enumerate(events):
        require(type(e) is dict and type(e.get("op")) is str and e["op"] in schema,
                "unknown event")
        op=e["op"]
        require(set(e)=={"op","rc",*schema[op]},"wrong event fields")
        rc=nat(e["rc"],(1<<31)-1)
        t,c=ident(e["thread"]),ident(e["context"])
        if op=="create":
            ident(e["device"])
            require(c not in seen,"reused generation")
        elif op=="push":
            ctx(c)
            require(not any(c in stk for stk in stacks.values()),"context in use")
        elif op=="pop":
            ctx(c); current(t,c)
        elif op=="destroy":
            ctx(c)
            require(not any(c in stk for stk in stacks.values()),"context in use")
            require(not any(v[0]==c for v in streams.values()),"live streams")
            require(not any(v[0]==c for v in buffers.values()),"live allocations")
        else:
            ctx(c);current(t,c)
            if op=="alloc":
                i,a,z=ident(e["buffer"]),nat(e["address"]),nat(e["size"],MAX_BYTES)
                require(i not in seen and a>0 and z>0 and z-1<=U64-a,"invalid allocation")
                require(live_bytes(c)+z<=MAX_BYTES,"context budget")
                require(all(b[0]!=c or a+z<=b[1] or b[1]+b[2]<=a
                            for b in buffers.values()),"overlapping allocation")
            elif op=="free":
                i=ident(e["buffer"]);res(buffers,i,c)
                require(not any(i in s[1] for s in streams.values()),"pending use")
            elif op=="stream_create":
                i=ident(e["stream"]);require(i not in seen,"reused generation")
            else:
                i=ident(e["stream"]);s=res(streams,i,c)
                if op=="stream_destroy":
                    require(not s[1],"pending work")
                elif op=="submit":
                    r=e["ranges"]
                    require(type(r) is list and 0<len(r)<=64,"invalid ranges")
                    ids=set()
                    for v in r:
                        require(type(v) is list and len(v)==3,"invalid range")
                        b,o,z=ident(v[0]),nat(v[1]),nat(v[2])
                        size=res(buffers,b,c)[2]
                        require(z>0 and o<=size and z<=size-o,"range outside allocation")
                        ids.add(b)
        # Failed driver call may reflect preceding asynchronous failure. No post-state is inferred.
        if rc:
            return {"status":"driver_error_state_unknown","index":n,"rc":rc,
                    "complete":False}
        if op=="create":
            fresh(c);contexts[c]=e["device"];stacks.setdefault(t,[]).append(c)
        elif op=="push":
            stacks.setdefault(t,[]).append(c)
        elif op=="pop":
            stacks[t].pop()
        elif op=="destroy":
            del contexts[c]
        elif op=="alloc":
            fresh(i);buffers[i]=(c,a,z)
        elif op=="free":
            del buffers[i]
        elif op=="stream_create":
            fresh(i);streams[i]=(c,set())
        elif op=="stream_destroy":
            del streams[i]
        elif op=="submit":
            s[1].update(ids)
        elif op=="sync":
            s[1].clear()
    return {"status":"complete" if not contexts else "open",
            "complete":not contexts,"contexts":len(contexts),
            "streams":len(streams),"buffers":len(buffers)}
