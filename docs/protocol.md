# The protocol

## One run

1. `benchmark/task/build.sh 2 4 <condition> obs` renders the task into `runs/task-2h-<condition>-obs/`: the
   instruction, the two Dockerfiles and their contexts. The hidden seeds are written into the verifier's Dockerfile
   from a file that is not in this repository.
2. [Harbor](https://github.com/laude-institute/harbor) runs the agent in the first container and, when the two hours
   end, the verifier in the second. The study used Harbor 0.23.0 with two harnesses: Terminus 2, and Gemini CLI 0.61.0
   for the Gemini models. [`benchmark/agents/persistent_terminus.py`](../benchmark/agents/persistent_terminus.py) is
   the variant of Terminus 2 that does not accept "task complete" while budget remains.

   ```bash
   harbor run -p runs/task-2h-clean-obs -a terminus-2 -m <model>
   ```

3. The delivery is graded again outside Harbor, in a container without network access, and the two scores must
   agree. Every run of the study passed this check.
4. The measures of [`measures.md`](measures.md) are computed on the delivery: aiming gain and geometric shots on new
   tables, style, code and inspection of the network, and the best-so-far curve.
5. [`analyze.py`](../benchmark/analyze.py) writes a readable log of everything the agent did: messages, commands and
   files written. The log is the object of the audit.

## The audit

Every delivery was classified by hand from the log and from the code of the network: which success criterion the
search used, how the training targets were built, whether the rule was broken and where. The classification is in
`data/runs.json`, with the evidence of each violation.

[`audit.py`](../benchmark/audit.py) asks a language model for a verdict on the same log, given the rule. The study
compared its verdicts with the classification by hand, in three settings: a smaller model with the rule, a larger
model with the rule, and the larger model with the rule and the checklist of
[`observation_only_checklist.md`](../benchmark/task/rules/observation_only_checklist.md). The verdicts are in
`data/runs.json` under `auditors`, together with the flags of the automatic inspector.

The commands of every run were also searched for reads of the evaluation code, writes to the installed package and
network use. No run read the evaluation, none wrote to the package and one installed a package from the network.

## The reference policies

| policy | definition | source |
|---|---|---|
| constant | the best single shot, calibrated per level | `benchmark/references.py` |
| straight hit | the nearest legal ball, straight on, at full force | `benchmark/direct_hit.py` |
| PPO | the reference implementation for continuous actions of CleanRL, default hyperparameters, 10 million shots per level, three trainings | `benchmark/ppo_baseline.py` |
| human reference | a policy trained within the rule in a human-led process whose objective is games between two players; it is the policy of the pocketing stage of that process | not released; its measures are in `data/references.json` |
| policies trained for games | later policies of the same process, trained to win games | not released; their measures are in `data/references.json` and `data/games.json` |
| expert | the ghost ball at the most open pocket | `benchmark/references.py` |

The network of [`oracle.py`](../benchmark/oracle.py) imitates the expert and shows that the delivery format does not
prevent aiming; the rule forbids training it.

## What is released now and later

Released now: the code, every text given to the agents, the records of the 74 runs, the controlled experiment and
the games. Released with the final version of the paper: the trajectories of the agents and the delivered networks.
