# G-Skill

G-Skill provides persistent task-skill and step-skill retrieval in its own
recipe. The GraphGPO source remains unchanged. G-Skill supports ALFWorld and
WebShop and uses BM25 retrieval only.

## Skill forms

G-Skill persists one state-transition graph per task instance. Its graph
construction follows the official GraphGPO recipe: an ALFWorld node contains
the raw observation, location/holding state, item-movement history, and the
full sorted admissible-command list; every active transition is added,
provided its executed action belongs to that step's admissible-command list;
the action that terminates a successful trajectory is always added and points
to the `success` node, even when it would otherwise be filtered or is a Skill
self-loop. Output-format validity is tracked separately and does not by itself
remove an otherwise admissible action. Task Skill is computed as the shortest
path from that graph's initial state to success.

For persistent Skill paths, informational commands (`examine`, `look`,
`inventory`, and `help`) and any failed command whose feedback contains
`Nothing happens` keep the previous node. The unmodified official anchor is
still passed to the GraphGPO reward graph, which continues to receive every
active transition.

When an executed action is a self-loop in the persistent Skill graph, the
next environment step reuses the current step's retrieved Step Skill and its
similarity scores. A non-self-loop transition performs a new retrieval as
usual.

The full command list is used only in the graph-node identity. BM25 indexes,
retrieval queries, and Task/Step Skill payloads use a compact observation made
from observation text, location/holding state, and item-movement history. They
do not contain the admissible-command list. Object and receptacle instance ids
are removed only from BM25 documents and queries; the observation shown in a
Skill remains unchanged.

```json
{"task":"put apple in fridge","history":"start --go to kitchen--> ... --put apple in/on fridge--> SUCCESS"}
```

Step Skill ranks normalized observed actions by
`helpfulness = d(source) - d(target)`. Only states with at least one positive
action are retrievable, and each retrieved state returns its three
highest-helpfulness observed actions by default. The returned actions can
include zero- or negative-helpfulness alternatives when fewer than three
positive actions were observed:

```json
{
  "task":"put apple in fridge",
  "observation":"at fridge",
  "actions":[
    {"action":"open fridge","helpfulness":1}
  ]
}
```

Object and receptacle instance ids are removed from Skill actions. When
multiple numbered actions normalize to the same action, the highest observed
helpfulness is used.

Task descriptions and observations have separate BM25 indexes. Their scores
are combined using `task_similarity_weight` and
`observation_similarity_weight`. BM25 indexes and candidate selection are
separated by ALFWorld task family (pick-and-place, clean, heat, cool, look-at,
and pick-two). Retrieval excludes the current task-instance graph, and newly
learned skills become visible only to later rollout batches. Zero-similarity
candidates are intentionally retained as retrieval noise.

Task and step skills use separate prompt sections. Disabled skill forms omit
their entire prompt section. Model output uses
`<thought>...</thought><action>...</action>` and actions must belong to the
filtered current ALFWorld action pool.

## Configuration

| Key | Default |
|---|---:|
| `g_skill.task_skill.enable` | `true` |
| `g_skill.task_skill.top_k` | `1` |
| `g_skill.graph.load_path` | `null` |
| `g_skill.graph.save_path` | `<experiment_dir>/skill_graphs` |
| `g_skill.step_skill.enable` | `true` |
| `g_skill.step_skill.top_k_states` | `2` |
| `g_skill.step_skill.top_k_actions` | `3` |
| `g_skill.step_skill.task_similarity_weight` | `0.5` |
| `g_skill.step_skill.observation_similarity_weight` | `0.5` |
| `g_skill.save_trajectories` | `true` |
| `g_skill.trajectory_output_dir` | `<experiment_dir>/trajectories` |

Each task-instance graph is saved atomically as one JSON file under
`<experiment_dir>/skill_graphs/`. The directory is loaded automatically when
present; `g_skill.graph.load_path` and `g_skill.graph.save_path` can override
it. Task and step skills are derived at retrieval time and have no separate
memory files. Repeated identical transitions are deduplicated while persisting.
Only the normalized, actually executed ALFWorld action is stored on an edge;
raw model output remains available in the separately recorded trajectory. The
initial state is selected by trajectory-first-state vote,
accumulated across the persisted graph. No embedding model or extra retrieval
dependency is required.

For WebShop, the shopping instruction is the stable task-instance identity and
the official GraphGPO page observation remains the reward-graph anchor. The
persistent Skill graph stores only actions that were available on the source
page; arbitrary `search[...]` payloads are accepted when that page exposes a
search bar, while `click[...]` must match a visible clickable. Identical pages
are treated as Skill self-loops. WebShop BM25 text and actions preserve product
numbers, sizes, prices, and other numeric specifications instead of applying
ALFWorld's object-instance normalization. All WebShop tasks share the WebShop
retrieval family, and retrieval still excludes the current task instance.

Every completed training and validation trajectory is stored as a separate
JSON file under `<trajectory_output_dir>/<split>/<global_step>/<task_uid>/`.
Each record includes the exact model input and output, observations, available
and selected actions, rewards, action validity, and the task/step skills and
similarity scores retrieved at every step. Files are written atomically.

Run the main-experiment scripts from the repository root:

```bash
# ALFWorld (e.g., Qwen2.5-3B-Instruct + G-Skill with GRPO or GraphGPO)
bash recipe/g_skill/scripts/run_qwen2_5_3b_alfworld_grpo.sh
bash recipe/g_skill/scripts/run_qwen2_5_3b_alfworld_graphgpo.sh

# WebShop (e.g., Qwen2.5-3B-Instruct + G-Skill with GRPO or GraphGPO)
bash recipe/g_skill/scripts/run_qwen2_5_3b_webshop_grpo.sh
bash recipe/g_skill/scripts/run_qwen2_5_3b_webshop_graphgpo.sh
```

See the top-level [README](../../README.md) for full installation, Qwen3-4B WebShop SFT warm-start, 5-seed evaluation, and ablation instructions. All path defaults are portable and contain no machine-specific absolute paths.
