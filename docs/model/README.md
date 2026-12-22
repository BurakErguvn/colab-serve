# Architecture diagrams

Start here if you are new to the code. Read the files in this order:

1. [components.md](components.md): the parts of the system and how a request travels through them.
2. [runtime-states.md](runtime-states.md): the states of the GPU runtime and the events that change them.
3. [types.md](types.md): the main types of each module and how they relate.

## Keeping them in sync

`scripts/check_model.py` compares the diagrams with the code. It runs in CI; run it locally with:

```bash
uv run python scripts/check_model.py
```

| Diagram | Checked | Not checked |
|---|---|---|
| Types | Every public class is shown, under its own module. Every class and member shown exists. | Relations, labels, and members that are left out |
| Runtime states | The states are exactly the members of `RuntimeState` | Transitions: compare them with `scheduler.py` by hand |
| Components | Nothing | Everything: update it by hand |

## Drawing rules

- Class diagrams stand under a heading that names their module, for example ``## `scheduler.py` ``. Each class is declared once, with `class Name`, in the section of the module that defines it. Relations may point to classes of other sections.
- Classes whose name starts with an underscore are optional. Type aliases such as `ReasoningEffort` are not drawn.
- Show only the members that help the reader, by name and without types: `+tier` or `+acquire()`.
- A class that is designed but not written yet has `<<planned>>` as the first line of its body. A planned state is declared as `state "NAME «planned»" as NAME`, because Mermaid drops `<<planned>>` from state names. The marker is not used in the components diagram, where nothing could check it. Remove the marker in the change that adds the code; the check fails until you do.
- The check rejects any line it does not understand in a class or state diagram, so keep to the syntax used in these files.
