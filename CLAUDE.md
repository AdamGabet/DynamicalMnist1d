# OpenWolf

@.wolf/OPENWOLF.md

This project uses OpenWolf for context management. Read and follow .wolf/OPENWOLF.md every session. Check .wolf/cerebrum.md before generating code. Check .wolf/anatomy.md before reading files.

---

## Jujutsu (jj)

This repo uses jj (colocated with git). On every edit, a JJ line is injected:
`JJ change=<cid> commit=<cmid> op=<opid>`. To revert: `jj restore --changes-in <cmid>`
or `jj abandon <cid>`. To inspect: `jj diff -r <cmid>`. To undo all: `jj op restore <opid>`.
Key commands: jj {st,log,diff,describe,commit,new,abandon,undo,git fetch/git push/bookmark,rebase}.
See `~/.claude/skills/jj/SKILL.md` for full reference.


