# Research notes

These are general lessons from four months of running the framework across several regions. They are about research method. No signal, result or non-public platform information is disclosed.

## 1. The binding constraint is crowding, not backtest quality

A strong backtest is the easy part. Most candidates that cleared every performance gate failed only because they were too correlated with alphas that were already in production. Many "different" candidates turned out to share one load-bearing leg, so they were really a single family.

What helped:

- **Combining different sources of crowding.** Mixing legs that are each crowded but crowded in different ways, then neutralising the mix, lowered correlation while keeping performance.
- **Sequential factor neutralisation.** Residualising on common factors (value, momentum, size) in a fixed order reduced overlap with the production pool. It sometimes weakened recent performance, so it has to be judged on both.

What did not help:

- **Using rarely used data fields.** A field few people have used does not guarantee low correlation. The information it carries can already be priced in through other data.

## 2. One family, one submission

Correlation with your own accepted alphas is checked at submission. Once one member of a family is accepted, its siblings are blocked. When a goal needs many accepted alphas, progress means finding new families, not better variants.

Self-correlation can be computed offline from daily PnL. In our checks the offline value matched the platform's value to four decimals. That let us screen candidates before spending any submission attempts.

## 3. A-share signals are not sign-symmetric

In a frictionless market, `-alpha` earns exactly the negative of `alpha`. In China A-shares it does not. Short-sale eligibility is restricted, settlement is T+1, and daily price limits stop some trades. Together these create a drag that does not depend on the signal's direction. This is well known in the market-microstructure literature, and our runs showed the effect clearly.

Practical consequences:

- Test both signs and keep the one that works. Do not assume that flipping a losing signal gives a winning one.
- Do not estimate a signal's strength as half the difference between its two signs. Smoothing a fast signal to cut turnover made it worse, so the gap between signs is not just a trading-cost problem.
- A hedged signal needs a clearly larger gross return than in a symmetric market before it is worth submitting.

## 4. Engineering lessons

- **The simulation budget is the scarce resource.** A cache keyed on the canonical payload, a proposal budget and an operator pre-flight check saved more time than any change to the search itself.
- **Asynchronous checks.** An unfinished check is not a failure. The pipeline treats "not computed yet" and "failed" as different states and never submits on an empty answer.
- **Let the server drive re-authentication.** Re-logging in on the server's 401 was more robust than assuming a session lifetime.
- **Align time series on the date intersection.** Comparing PnL series only when they are the same length silently drops days and misses real overlap.

## 5. How the experiments were run

Each round was written down as a plan before any simulation ran. The plan listed the hypotheses, the cases, the decision rule and what would count as a candidate. It was then hashed, and the hash was checked again before the live run.

The results file reports against that plan. Deviations, such as a network failure that forced a rerun, are logged separately.

Three rules kept the search from turning into p-hacking:

- Do not flip a failed leg's sign to rescue it.
- Do not run fine parameter sweeps once a direction has failed.
- Mark each claim either *verified*, meaning backed by a platform number, or *inferred*.
