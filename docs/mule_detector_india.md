# Catching UPI mule rings by the shape of the money

*Vivaan Parekh · FinLab project 04 · draft for the Diamond Challenge, December 2026*

## The problem

Indians reported roughly **₹20,000–22,500 crore** lost to cyber fraud in 2025, and about three-quarters of it came from fake investment schemes ([ThePrint](https://theprint.in/india/cybercrime-saw-24-spike-in-2025-indians-lost-rs-22495-crore-mainly-in-investment-scams/2859930), [Free Press Journal](https://www.freepressjournal.in/mumbai/over-24-lakh-cyber-complaints-22495-crore-fraud-reported-in-2025)). Scammers rarely keep stolen money in their own accounts. Instead they route it through **mule accounts**: bank accounts rented, bought or borrowed from ordinary people, often students answering a "part-time job" ad.

India's Cyber Crime Coordination Centre (I4C) describes the flow in layers ([The Ken](https://the-ken.com/story/flagged-3m-mule-accounts-declined-rs-25k-cr-in-fraud-transactions-then-who-knows/), [Business Standard](https://www.business-standard.com/india-news/centre-freezes-450-000-mule-bank-accounts-used-in-cyber-fraud-schemes-124111200320_1.html)):

- The victim pays a **Layer 1** account.
- Layer 1 passes the money to **Layer 2** within minutes.
- Layer 2 passes it to **Layer 3**.
- Layer 3 empties the account through ATMs, crypto sellers or gold.

The registry I4C shares with banks had flagged about **32 lakh Layer 1 accounts** by mid-2026, and the RBI Innovation Hub built **MuleHunter.AI**, now used by a growing list of banks, from 19 mule behaviour patterns ([Business Standard](https://www.business-standard.com/finance/news/rbi-innovation-hub-develops-mulehunter-ai-to-combat-mule-account-frauds-124120601042_1.html), [Business Standard](https://www.business-standard.com/industry/banking/15-more-banks-to-adopt-rbi-s-mulehunter-fraud-detection-tool-by-october-125080101845_1.html)).

The hard part: **each mule payment looks normal on its own.** A ₹15,000 UPI transfer to a person is ordinary. What gives it away is the pattern around it: money that arrives and leaves within an hour, between accounts that share a phone, ending in ten ₹10,000 ATM withdrawals at 2 a.m.

## What I built

A free, open-source tool that turns payments into a **network** (accounts are dots, payments are arrows) and looks for rings in it. It compares three detectors on the same accounts:

1. **One payment at a time** (Isolation Forest anomaly detection). This is how many fraud systems start.
2. **Account flow features + gradient boosting.** The model gets 16 measurements per account, including:
   - how fast money is passed on
   - how much of it passes through
   - how many accounts are two hops upstream
   - how often amounts sit just under the ₹1 lakh UPI limit or the ₹50,000 PAN limit
   - how much leaves as cash or crypto
   - how many accounts share the device
3. **A graph neural network** (GraphSAGE, PyTorch Geometric). It also learns from each account's neighbours, so an account that only looks a little odd, but sits between odd accounts, gets caught.

Flagged accounts that pay each other are joined into **rings**, which can be exported to Neo4j for investigators.

### The data, honestly

Labelled mule data stays inside banks, so I followed the standard research approach (IBM's AMLSim does the same) and **simulated** a payments network.

The ordinary side has 3,000 people with salaries, UPI shopping, rent, friends paying friends, kirana-style traders and ATM cash. It also includes legitimate look-alikes on purpose: remitters who forward their salary to family, bill-splitters, families sharing a phone, and brand-new accounts.

The fraud side hides 14 rings modelled on three Indian scams:

| Ring type | How the simulation models it |
|---|---|
| **Layered L1→L2→L3** | Victims pay ₹1,000–25,000 (sometimes ₹90,000–99,999). Money moves through layers within minutes to hours. Layer 3 cashes out at ATMs and through P2P crypto. |
| **Task / investment scam** | Each victim pays rising amounts (₹1k → ₹5k → ₹20k → ₹49k) over several days. |
| **Digital arrest** | 2–4 frightened victims pay ₹90,000–99,999 (just under the UPI daily limit) for several days in a row. |

60% of mules are "recruited" accounts: older and with a normal salary and shopping history, so "new account" alone can't find them. My first version was too easy (every model scored 100%), so I made the legitimate side deliberately confusing until the baseline struggled.

## Results

Models are tested on rings they never saw during training (the split is by ring, not by account). The ranges are across three random seeds, and you can reproduce them with `python -m projects.mules.bench`.

| Detector | Precision | Recall | F1 | Rings caught |
|---|---|---|---|---|
| One payment at a time | 20–32% | 28–59% | **0.23–0.42** | 17–50% |
| Account flow features | 93–100% | 56–70% | **0.71–0.80** | 83–100% |
| Graph neural network | 98–100% | 73–85% | **0.84–0.91** | **100%** |

The GNN found every held-out ring on all three seeds and wrongly flagged at most one legitimate account out of about 1,300 in the test set.

**What surprised me:**

- **Layer 1 is the hardest layer for the network model.** It caught 63% of Layer 1 mules, against 97% of Layer 2 and 90% of Layer 3. Layer 1 accounts touch a victim once or twice and look almost ordinary. Victim complaints work the opposite way: they name Layer 1 directly, which is exactly what I4C's registry collects. So the network approach doesn't replace complaints; it **picks up the trail from Layer 1 and follows it to Layer 2 and 3**, where the money actually leaves.
- **Digital-arrest rings are the one case where single-payment checks do about as well** (76% vs 74%). Repeated ₹90,000+ transfers from one person stand out on their own.

## Limits

- The data is simulated. The numbers show that the method works on realistic patterns, not how it would perform at a real bank. Real data would have far more legitimate accounts per mule, and precision would fall.
- The simulation is mine, so it may encode my assumptions. The next step is to test on the public IBM AMLSim / SAML-D datasets, or on anonymised bank data through a partner.
- Freezing an account hurts if the flag is wrong: The Ken reports legitimate customers struggling to unfreeze accounts. Any real use needs human review and a clear way to appeal.

## Next steps

1. Validate on public AML benchmark datasets (by January).
2. Add time-aware graph models, since mules are active for days, not months.
3. Talk to one bank fraud team or a cyber-police cell about what they need from a tool like this.
4. Publish the code and a short write-up, and offer it to student cyber-awareness programmes as a teaching demo.

*Live demo and code: FinLab → Mule Ring Detector (choose "India · UPI · ₹"). Figures above are from news reports of MHA/I4C data and should be checked against the official releases before final submission.*
