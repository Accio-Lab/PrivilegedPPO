# A Deep Dive into Privileged Critics for Agentic RL

Xintong Zhang<sup>1,2</sup>, Yingqi Peng<sup>1</sup>, Zicheng Liu<sup>1</sup>, Wenhui Chen<sup>1</sup>, Shuyi Ouyang<sup>1</sup>, Zijian Zou<sup>1</sup>, Guannan Zhang<sup>1</sup>, Yuwei Wu<sup>2</sup>, Zhi Gao<sup>2,†</sup>, Hongwei Xue<sup>1,†</sup>

<sup>1</sup> Accio Team, Alibaba Group<br>
<sup>2</sup> Beijing Key Laboratory of Intelligent Information Technology, School of Computer Science & Technology, Beijing Institute of Technology

<sup>†</sup> Corresponding authors. This work was done during Xintong Zhang’s internship at the Accio Team, Alibaba Group.

[Project Page](https://accio-lab.github.io/PrivilegedPPO/) · [Method](#method) · [Training Curves](#training-curves) · [Benchmark Results](#benchmark-results) · [Analysis](#analysis) · [Case Studies](#case-studies) · [Discussion](#discussion) · [Citation](#citation)

## Overview

In long-horizon tasks, an agent makes many interdependent decisions before receiving a single terminal reward. Proximal Policy Optimization (PPO) relies on a critic to estimate expected returns throughout the interaction, yet the interaction history alone may leave out details of how the evaluator scores the outcome. Many training environments already encode those details in grading rubrics, functional tests, and verification scripts.

**Can task evaluation criteria help critics estimate returns more accurately and improve policy performance and sample efficiency in long-horizon agent tasks, where sparse and delayed rewards make it difficult for critics to estimate returns from interaction histories alone?**

**Privileged PPO** gives the critic access to the evaluation criteria already used to compute terminal rewards. Across Work General, Code, and Terminal, we compare it with Standard PPO under matched rollout budgets. The actor sees only its interaction history during training and deployment. The method requires no additional annotations, rollouts, or actor inference costs.

Privileged PPO improves mean critic explained variance (EV) and mean training reward in all three domains. It outperforms Standard PPO by **0.76–3.37 points** on five held-out benchmarks and reaches the same training reward targets with **10.4%–18.7% fewer rollouts**.

![Privileged PPO, training reward by domain, mean gains in explained variance and reward, and held-out scores](assets/figure-1.png)

## Method

**The two PPO variants differ only in what the critic observes.** Given the interaction history $h_t$ and the task's evaluation criteria $z$, the two critics estimate the expected terminal reward $R$ as follows.

| Method | Actor input | Value estimate |
| --- | --- | --- |
| Standard PPO | $h_t$ | $V^\pi(h_t) = \mathbb{E}_\pi[R \mid h_t]$ |
| Privileged PPO | $h_t$ | $V^\pi(h_t,z) = \mathbb{E}_\pi[R \mid h_t, Z=z]$ |

Both variants use separate actor and critic models and the same scoring procedure. The privileged critic receives the task specification fixed before the episode begins. For example, in Code it sees the tests that a patch must pass, while the evaluator runs those tests on the completed patch to determine the reward.

| Domain | Training environment | Additional input to the privileged critic |
| --- | --- | --- |
| Work General | MiMo General | Grading rubric |
| Code | MiMo Code | Test command and test patch |
| Terminal | TMax | Test command and verification script |

![Standard and Privileged PPO use the same scoring rules. Only the privileged critic receives the criteria as input.](assets/figure-2.png)

**Why can evaluation criteria improve value estimation?** They can reveal information about the final reward that the critic cannot infer from the interaction history alone. For example, two patches may both prevent a crash, but the tests specify which behavior the program should produce.

**How does this affect the actor?** With a single terminal reward and $\gamma = \lambda_{\mathrm{GAE}} = \lambda_{\mathrm{target}} = 1$, the raw advantage of each agent-generated token in a complete episode is $A_t = R - v_t$, where $v_t$ is the frozen critic's prediction immediately before that token. On the same trajectory, switching critics changes the raw advantage by

$$
A_t^{\mathrm{priv}} - A_t^{\mathrm{std}} = v_t^{\mathrm{std}} - v_t^{\mathrm{priv}}.
$$

Even when the reward stays fixed, these corrections can change how much each trajectory contributes to the actor's policy gradient.

## Training Curves

We use [Dressage](https://github.com/Accio-Lab/Dressage) for multi-turn agent rollouts and PPO training. In each domain, both methods start from MiMo-V2.6-Distill-Qwen-9B and use one rollout per prompt, 128 rollouts per batch, and a 10-step critic warm-up. Both critics bound their value predictions to (0, 1).

The left panels show training reward. The right panels show critic explained variance (EV), which measures how well the critic accounts for variation in returns. We report mean gains over the common training interval.

### Work General · grading rubrics

Both policies earn higher rubric scores as training progresses, with Privileged PPO leading for most of the run. Giving the critic the grading rubric raises mean EV by **0.035** and mean reward by **0.019** relative to Standard PPO.

![MiMo General training reward and critic explained variance for Standard and Privileged PPO](assets/work.png)

### Code · functional tests

Privileged PPO achieves a higher average success rate than Standard PPO in both the middle and later stages of training. Over the common training interval, mean EV increases by **0.013** and the training success rate by **2.6 percentage points**.

![MiMo Code training reward and critic explained variance for Standard and Privileged PPO](assets/code.png)

### Terminal · environment verification scripts

Terminal shows the largest gains in both mean critic EV and training reward. On TMax, providing the verification procedure to the critic raises mean EV by **0.048** and the training success rate by **5.7 percentage points**.

![TMax training reward and critic explained variance for Standard and Privileged PPO](assets/terminal.png)

## Benchmark Results

**Privileged PPO improves scores on all five held-out benchmarks.** The largest gains are on Terminal-Bench 2.1 (+3.37 points) and JobBench (+3.02 points). We evaluate Work General at step 160 and Code and Terminal at step 150.

| Domain | Benchmark | Base | Standard PPO | Privileged PPO | Gain (points) |
| --- | --- | ---: | ---: | ---: | ---: |
| Work General | JobBench | 17.1 | 19.2 | **22.2** | +3.0 |
| Work General | OfficeQA Pro v1 | 21.1 | 25.6 | **26.3** | +0.8 |
| Code | SWE-bench Verified | 64.2 | 65.6 | **66.6** | +1.0 |
| Code | SWE-bench Pro | 45.0 | 46.2 | **47.6** | +1.4 |
| Terminal | Terminal-Bench 2.1 | 36.0 | 49.4 | **52.8** | +3.4 |

*Base denotes MiMo-V2.6-Distill-Qwen-9B before PPO training. Gains are computed relative to Standard PPO before rounding.*

## Analysis

### Does privileged information improve training sample efficiency?

**Privileged PPO reaches the training reward target with fewer rollouts in all three domains.** The reduction is 13.25% in Work General, 18.71% in Code, and 10.37% in Terminal. In Code, the rollout count falls from 19,840 to 16,128, a saving of **3,712 rollouts**.

![Training reward against rollout count, with target crossings and rollout savings for each domain](assets/efficiency.png)

We set each domain's target to Standard PPO's trailing 20-step mean reward at its evaluation checkpoint. For each method, we record the first of five consecutive steps at which the same moving average meets or exceeds the unrounded target. We count all rollouts before filtering, including critic warm-up.

### Does privileged information improve within-task trajectory ranking?

**The privileged critic ranks attempts at the same task more accurately in every domain under all three comparisons.** When we average critic values over all agent-generated tokens, ranking accuracy rises from **63.5% to 78.4%** across 384 pairs.

At step 150, both critics score the same 128 pairs per domain. Each pair contains two attempts at the same task with different terminal rewards. A ranking is correct when the critic assigns a higher value to the attempt with the higher reward. Ties count as half a point. Each agent turn is a contiguous sequence of tokens generated by the agent.

- **Final** uses the value immediately before each attempt's final turn.
- **Matched** compares values just before turn *k* in both attempts, where *k* is the number of turns in the shorter attempt.
- **Mean** averages values over all agent-generated tokens in each attempt.

![Mean EV gains and within-task ranking accuracy gains under the Final, Matched, and Mean comparisons](assets/ranking.png)

Code shows the smallest gain in mean critic EV (+0.0129) but the largest gain in ranking accuracy under *Mean* (**+21.9 percentage points**). Code also leads under *Final* (+17.6 percentage points) and *Matched* (+16.0 percentage points).

### How does privileged information reshape the actor's learning signals?

**Most of the change in raw advantages comes from shifts in each trajectory's mean advantage.** At step 150, we evaluate both critics on the same trajectories sampled by the standard actor without filtering by reward. With equal weight assigned to each trajectory, shifts in trajectory means account for 76.2% of the mean squared change in raw advantages in Work General, 83.5% in Code, and 76.5% in Terminal.

**Zero-reward attempts account for a larger share of the batch gradient projection in all three domains.** In a separate replay experiment, we hold the step-150 standard actor and replay batches fixed and vary only the critic. We compute per-task actor gradients using raw advantages and measure how much zero-reward attempts contribute along the batch gradient direction before any optimizer update.

![Gradient contributions from zero- and nonzero-reward attempts, with projection shares under each critic](assets/projection.png)

The mean projection share rises from **61.51% to 83.54%** in Work General, **58.44% to 85.27%** in Code, and **72.73% to 95.93%** in Terminal. In Code and Terminal, it increases in every replay batch. The mean gradient norm of failed attempts also increases by 28.5% in Code and 35.1% in Terminal.

On zero-reward attempts, $A_t = -v_t$, so higher value estimates give tokens more negative weights in the policy gradient. The privileged critic therefore gives greater relative weight to negative feedback from these attempts.

## Case Studies

We selected one task per domain where Privileged PPO scored higher. At step 150, we replayed each recorded attempt with both critics, keeping the actions and observations fixed.

- **Work General.** The rubric valued a duplicate item at £42,000. On an incorrect answer that earned 0.286, the privileged critic predicted 0.383 just before the last token, compared with 0.822 for the standard critic.
- **Code.** One patch rejected `1:00` as a format error. The other accepted it as `01:00`, as the regression tests required. Just before the final answer, the standard critic slightly favored the failing patch. The privileged critic ranked the passing patch higher, assigning it 0.7096 versus 0.5004 for the failing patch.
- **Terminal.** The agent saved a SQL command instead of its execution plan and received zero reward. On the final answer, the mean raw advantage shifted from −0.199 with the standard critic to −0.855 with the privileged critic.

[View the three annotated trajectories on the project page](https://accio-lab.github.io/PrivilegedPPO/#cases)

## Discussion

A reference solution shows one way to complete a task. Evaluation criteria specify what the evaluator checks. This distinction matters when several approaches look plausible from the interaction history, as in the two patches above.

Larger gains in critic EV did not consistently translate into larger gains in training reward. Code showed the smallest EV gain and the largest improvement in ranking attempts at the same task. With the actor and trajectories held fixed, shifts in each trajectory's mean advantage explained most of the change in raw advantages. Zero-reward attempts accounted for a larger share of the batch gradient projection in all three domains.

## Citation

Coming soon
