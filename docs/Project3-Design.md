# MAMR | NVIDIA’s position in the AI economy

**Multi-agent competitive research and strategy simulation**

Design v1.0 · Pre-implementation · Repository `NVDA_MultiAgent_AI`

## 1. The decisions this project should support

**Business question.** Which products, prices and deliverable volumes would let Google, AMD or Arm-based suppliers win workloads that would otherwise go to NVIDIA? How could NVIDIA respond while protecting gross profit?

**Engineering question.** When does parallel specialist research improve an answer enough to justify its extra cost and delay? Compare a single researcher, a specialist team and the full strategy workflow on the same evidence.

[Project2](https://github.com/rajkay2/NVDA_RAG) traced how an event at NVIDIA might affect CoreWeave, Nebius, Applied Digital and IREN. MAMR (Multi Agent Market Researcher) follows the relationship in the other direction. A buyer’s choice of infrastructure can affect NVIDIA’s sales, bargaining power and profitability. We retain Project2’s hybrid retrieval, passage-level evidence, financial calculations and qualitative scenarios.

The central hypothesis is that NVIDIA could lose share while growing revenue and gross profit. Test it separately for training and inference. A shift toward inference could favor specialized hardware where utilization is predictable. Migration costs, software maturity or supply shortages could reverse that conclusion.

| Horizon | Decision | Evidence to prioritize |
|---|---|---|
| Next two quarters | Which changes can affect near-term orders or the stock outlook? | Delivery dates, guidance, disclosed commitments and catalysts |
| One to three years | Which alternatives can win repeat deployments? | Cost per completed workload, migration effort, supply and customer adoption |
| Three to five years | Who captures the economic value of AI infrastructure? | Changes in platform control, software compatibility and sustained margins |

Every answer should identify the buyer, workload, geography, measurement period and market denominator. Separate an operational outlook from a stock-price view. Avoid price targets or probabilities without supporting evidence.

## 2. Decisions and boundaries

| Agreed direction | Design consequence |
|---|---|
| Hybrid autonomy | LangGraph controls routing, permissions, budgets and stopping. Specialists choose queries and tools within those limits. |
| Hybrid knowledge management | Four company collections plus shared industry evidence. Index a source once and reference it across companies. |
| One user interface | The supervisor owns the conversation. Each selected specialist returns a structured result to that supervisor. |
| Planner–executor | After research, the planner gives the executor a synthesis plan. The executor owns the draft and uses the requested analyses. |
| Public research inputs | No paid data subscriptions. Record usage restrictions and missing data. Model inference may still cost money. |
| Supplier and customer simulation | Independent competitor moves, a feasible NVIDIA response and one evaluator for multiple buyer profiles. Supply constraints enter as evidence. |
| Interoperability | MCP for external tools. Optional local A2A demonstration for AMD. Native AMD remains the default. |
| Comparative evaluation | Measure incremental quality, latency and cost against simpler workflows. |

**Proposed defaults.** OpenAI models, LangChain tools, ChromaDB, SQLite checkpoints, local logs, optional LangSmith tracing, Jupyter notebooks and a Streamlit dashboard. The budget numbers, persona weights, scoring rubric and notebook sequence below are starting points. No services, subscriptions or research runs are required to review this design.

## 3. Research assignments

| Specialist | Product question | Pricing question | Volume question |
|---|---|---|---|
| NVIDIA | How do GPUs, CUDA, interconnects and complete systems perform on the buyer’s workload? | What premium can performance, utilization and support sustain? | How much comparable capacity can arrive by the buyer’s deadline? |
| Alphabet / Google | Which workloads can move to TPUs and what software changes follow? | How do cloud rental economics differ from Google’s undisclosed internal costs? | Separate internal substitutions from external TPU rentals and new demand. |
| AMD | Can Instinct and ROCm meet performance, reliability and migration requirements? | What discount covers porting, support and utilization differences? | Distinguish commitments, deliveries and productive installations. |
| Arm | Which CPU designs complement accelerators and which change the compute mix? | How do licensing or system costs affect buyer economics and supplier value capture? | Track design wins, deployed CPUs and measured changes in accelerator use separately. |

Assess hardware, software switching costs, networking, operating economics and ecosystem dependence together. A server can contain both an Arm-based CPU and an NVIDIA GPU. Count displacement only when a comparable workload demonstrably requires fewer NVIDIA resources. Google can also buy NVIDIA while offering TPUs.

## 4. How a request moves through the system

**Research path**

User → Supervisor → Selected specialists in parallel → Supervisor collects results → Planner → Executor → Validator → Supervisor → User

**Optional analysis inside the executor’s plan**

Independent competitor proposals → NVIDIA response → Customer evaluation → Local calculations → Comparative synthesis

| Stage | Owner and output | Stop or recovery rule |
|---|---|---|
| Scope | Supervisor records the question, date, horizon, workload, buyer, selected specialists and budget. | Ask for clarification only when ambiguity changes the decision materially. |
| Delegate | LangGraph sends one assignment per selected company. Specialists retrieve, inspect, refine and return findings. | Reuse fresh evidence. Stop on sufficient coverage, timeout or budget limit. |
| Collect | Supervisor receives a terminal status for every selected task and reconciles overlapping evidence. | Retry only missing evidence if affordable. Preserve disagreements and partial results. |
| Plan | Planner identifies comparisons, formulas, missing inputs, conditional strategy steps and report sections. | Skip simulation for factual questions. Reject steps that exceed the remaining allowance. |
| Execute | Executor follows the plan, obtains any strategy and customer results, and writes the report. | Use ranges or explicit unknowns for unsupported inputs. |
| Review | Validator checks sources, periods, units, arithmetic, assumptions and counterevidence. | Allow one funded correction and recheck. Suppress unsupported conclusions if review fails. |
| Deliver | Supervisor returns the validated text, sources, uncertainty, cost and follow-up context. | Return a qualified partial answer if necessary. Never label an incomplete review as approved. |

The competitive analyst proposes a separate commercial rationale for each competitor. The defense analyst considers selective discounts, bundles, software improvements or delivery changes. The customer evaluator scores feasible offers. Local calculations and an independent validation pass perform the judging function without another debate loop.

## 5. Communication, state and memory

| Record | Required contents | Ownership and merge rule |
|---|---|---|
| Request | Conversation ID, run ID, original query, cutoff date, scope, mode, permissions | Supervisor sets once per run. Follow-ups get new run IDs. |
| Assignment | Task ID, company, objective, metrics, horizon, allowed tools, deadline and cost reservation | Supervisor creates. A retry retains the task ID and adds an attempt ID. |
| Research package | Status, summary, product, pricing, volume, NVIDIA implications, claim references, gaps, confidence rationale and usage | Each specialist writes its own package. Merge by task and attempt, never by completion order. |
| Evidence registry | Source ID, URL, publisher, date, period, locator, excerpt, units, classification and limitations | Deduplicate by source version and passage. Preserve conflicting claims. |
| Plan and scenarios | Ordered steps, dependencies, assumptions, offers, response, buyer scores, calculation results | Planner owns the plan. Each analysis step records its inputs and produces a separate result. |
| Report and review | Draft version, finding-level checks, corrections, approval status and final answer | Executor writes drafts, validator writes reviews, supervisor releases the answer. |
| Operations | Reserved and actual usage, timestamps, cache hits, retries and errors | Budget manager reconciles each call once, including failed attempts. |

Use typed Pydantic contracts at boundaries. LangGraph reducers merge parallel outputs. A task ends as complete, partial, failed or timed out. Late responses cannot overwrite a released report. The supervisor waits only for selected tasks.

**Working memory** holds the current graph state. **Conversation memory** retains scoped checkpoints so a follow-up can change one assumption. **Research memory** stores documents and reusable findings keyed by company, workload, date, source version and retrieval settings. Invalidate affected findings when evidence changes. Keep hypothetical prices out of the factual cache.

## 6. Evidence and tool design

### Public evidence pipeline

Collect documents on demand, check access terms, record publication and reporting dates, deduplicate, preserve headings and table units, split into cited passages and index them. Use dense and BM25 retrieval followed by cross-encoder reranking. Store structured prices and financial series with their original units and timestamps.

| Evidence | Preferred public source | Main check |
|---|---|---|
| Financial results and risks | [SEC EDGAR](https://www.sec.gov/edgar/search/) and company investor relations | Match fiscal periods, reporting entities and accounting bases. |
| Products and roadmaps | Technical documentation, earnings materials and launch announcements | Distinguish announced, available and deployed products. |
| Performance | [MLCommons](https://mlcommons.org/benchmarks/) and disclosed workload tests | Match model, precision, quality, latency, batch size, system configuration and power boundary. |
| Rental economics | [OCI](https://www.oracle.com/cloud/price-list/), [AWS](https://aws.amazon.com/ec2/pricing/), [Azure](https://azure.microsoft.com/en-us/pricing/) and [Google Cloud](https://cloud.google.com/pricing) | Match region, commitment, billing unit, host resources, networking and availability. |
| Adoption and supply | Buyer disclosures and public TSMC, Micron and SK hynix materials | Avoid converting aggregate capacity into company shipments without allocation evidence. |
| Market reaction | Permitted public price histories and dated disclosures | Adjust for splits and market moves. Flag simultaneous events and uncertainty about causation. |

Classify each claim as **reported, announced, measured, estimated, derived or assumed**. Link derived values to the formula and inputs. A commitment supports a claim about intent, not proof of delivery. Where two sources disagree, compare their definitions and dates before selecting a value or retaining a range.

Specialists normally search their own collection and the shared industry collection. Cross-company synthesis and validation can inspect all five. Store OCI and other buyer disclosures in the shared collection with buyer, supplier and workload tags.

### MCP and A2A boundaries

The tool gateway exposes read-only MCP capabilities for SEC filings, RAG retrieval, market data, web research and cloud pricing. Start with local stdio servers and add integrations only when tested. Restrict each role to its required tools. Treat downloaded content as evidence, never as instructions. Limit response size, redact credentials from logs and keep external tracing optional.

Native tools handle arithmetic, scenario grids, customer scoring and budget enforcement. Agents cannot override spending limits. The optional AMD A2A service publishes an Agent Card, accepts the same assignment, reports task status and returns the same research package. Bind locally, authenticate callers and propagate cancellation. Compare native and A2A results on a fixed fixture. Avoid duplicate execution if delivery status is uncertain.

## 7. Modeling product, pricing and volume

First define a unit of useful work. For inference, use a million accepted output tokens at fixed quality, input mix and latency. For training, use a completed run reaching a specified quality target by a deadline. Compare offers at the same demand level and include idle time.

1. **Product gate.** Eliminate configurations that fail quality, compatibility, power, locality or delivery requirements. Mark unverified eligibility separately.
2. **Price threshold.** Compare acquisition or rental, energy, host, networking, support and migration over the same useful life. Avoid counting costs already included in a rental rate. Solve for the highest alternative price that meets the buyer’s savings requirement.
3. **Volume threshold.** Divide target workload by useful throughput per deployed system over the period and round up. Apply utilization once. Cap feasible uptake at the lowest of supply, power, deployment capacity and buyer demand, expressed in comparable units.
4. **NVIDIA response.** Recalculate after a plausible change in price, software efficiency, bundling or delivery. Account for the effect on NVIDIA’s unit economics.
5. **Sensitivity.** Vary only the uncertain drivers that could reverse the outcome. Reuse one research package across NVIDIA bull, base and bear cases. Record what evidence would change the conclusion.

### Worked example — OCI evaluates AMD

**Hypothetical question.** If AMD discounted a comparable system by 30%, would OCI switch an inference workload? All figures below are invented for testing. They describe neither actual supplier quotes nor OCI procurement.

The supervisor selects NVIDIA and AMD. Both return workload evidence and the shared collection supplies OCI constraints. The planner requests a break-even price, a capacity test and a counteroffer. The executor uses a normalized cost index for identical work over one period.

| Cost component | NVIDIA today | AMD proposal | NVIDIA counteroffer |
|---|---:|---:|---:|
| Equipment cost allocated to the work | 100 | 70 | 90 |
| Other operating costs | 20 | 25 | 20 |
| Migration cost in this period | 0 | 15 | 0 |
| **Total** | **120** | **110** | **110** |

AMD saves 10 points, or 8.3% of the original total. After NVIDIA’s response, AMD breaks even at an equipment price of 70. If the buyer requires 10% savings against the revised offer, AMD’s total must be at most 99. With 40 points of other costs, equipment must cost at most 59, a 41% discount from the original 100.

Assume the buyer needs 1,000 units of useful work each period and one AMD system supplies 8 units after utilization. Full coverage requires 125 systems. If only 80 can arrive, AMD can cover at most 640 units, or 64%, assuming the workload can be split. Recalculate fixed migration costs for that smaller deployment before recommending any split.

**Decision.** Under the assumed savings rule the buyer retains NVIDIA after the counteroffer. A real answer would require negotiated pricing, measured throughput and a delivery schedule. Public cloud rental prices alone cannot establish OCI’s procurement cost. If evidence is missing, report the threshold and leave the purchase decision unresolved.

### Buyer profiles and financial impact

One evaluator applies editable profiles for AWS, Azure, Google Cloud and OCI individually, plus Meta, AI laboratories, neoclouds, enterprises and sovereign AI buyers. For OCI, examine deployment deadlines, network performance, contracted demand, financing and supplier concentration. For neoclouds, emphasize utilization and resale economics.

After eligibility checks, score performance, TCO, software, availability, energy efficiency and independence. A provisional hyperscaler weighting is 20%, 25%, 15%, 15%, 15% and 10% respectively. Document any change and check whether modest weight shifts reverse rankings. Avoid double counting power costs and efficiency. A score ranks offers. Estimating purchases also requires demand, commitments, capacity and an explicit allocation rule.

Calculate revenue as delivered units times realized price, and gross profit as revenue less cost of goods sold. Gross margin equals gross profit divided by revenue. Use market size times revenue share as a separate cross-check. Separate incremental demand from displaced NVIDIA orders and discounts on retained units. Keep accelerator results distinct from consolidated company margins. Do not add cloud service revenue, chip sales and licensing revenue into one market denominator.

## 8. Cost and reliability controls

| Mode | Scope | Spending rule |
|---|---|---|
| Quick | Relevant specialists and factual synthesis | Prefer cached findings. Skip competitive simulation. |
| Standard | Up to four specialists, one independent move per competitor, one NVIDIA response, one buyer evaluation | Use one batch of deterministic scenarios. Target at most 16 model calls. |
| Deep | Additional evidence or up to three rounds | Requires explicit selection and a separately approved spending ceiling. |

**Proposed standard allocation.** One routing call, eight specialist calls at most, one planner, one combined competitor assessment, one defense, one buyer evaluation, one executor and one validator total 15. Reserve the sixteenth for a correction or retry. If a correction needs a model recheck, fund it from unused calls or return a qualified draft with unresolved claims removed. Tool-selection calls count toward the same ceiling.

Before dispatch, reserve the maximum allowed input and output cost for each concurrent branch and protect enough budget for synthesis and review. Reconcile actual usage after each call. Apply the first limit reached across dollars, tokens, calls and wall time. A proposed specialist timeout is 120 seconds. Retry transient failures only within the reservation. Return cached evidence or a partial response on exhaustion.

**Cost gate.** Calibrate with local fixtures first. Set a per-request and benchmark dollar ceiling before paid execution. No dollar amount has been agreed. Disable automatic paid runs and background refresh by default. Log model, tokens, tool calls, elapsed time, cache status, spend and failure reason per task.

## 9. Comparative evaluation

| Configuration | Included capabilities | What the comparison tests |
|---|---|---|
| A · Single-agent RAG | One researcher, hybrid retrieval and shared tools | Baseline quality and cost |
| B · Multi-agent RAG | Routed specialists, parallel research and planner–executor | Incremental value of specialization and synthesis |
| C · Full system | B plus strategy, buyer modeling, calculations and validation | Added value of the complete workflow |

Freeze the evidence cutoff, retrieval corpus, tool snapshots, question wording, model version and common spending ceiling. Give all configurations access to the same underlying evidence and arithmetic. Record actual spend. Keep generated answers separate across configurations. Report cold and warm cache measurements separately. A comparison between B and C measures the combined effect of several features.

### Golden dataset specification

Prepare five questions per category, for 30 total. Each record contains a question ID, difficulty, cutoff, reference passages, expected scope and routing, required calculations, acceptable uncertainty, disallowed inferences and a grading rubric. Reserve unseen cases for the final comparison. The following six examples define coverage for the future dataset.

| Category | Example | Critical grading check |
|---|---|---|
| Single company | What supports NVIDIA’s software premium? | Distinguishes switching evidence from vendor claims |
| Comparison | Which TPU and GPU inference results are comparable? | Matches quality and workload conditions |
| Product, price and volume | What AMD offer meets the buyer’s savings and capacity targets? | Solves both thresholds with consistent units |
| Customer choice | Would OCI switch after NVIDIA’s counteroffer? | Recognizes missing procurement evidence |
| Competitive response | Should NVIDIA discount or improve utilization? | Compares gross profit under both responses |
| Multi-hop reasoning | How might TPU adoption affect NVIDIA and a neocloud? | Separates direct substitution from indirect exposure |

### Scoring and decision rule

Proposed weights are factual accuracy 25%, citation support 20%, completeness 15%, reasoning 15%, strategic insight 10%, cost 10% and latency 5%. Score each dimension from 0 to 100 against a predefined rubric. Publish quality separately from cost and speed. Normalize applicable quality weights when a factual question needs no strategic recommendation.

Use deterministic checks for arithmetic, citations resolving to a passage, routing and budget compliance. A blinded judge checks whether the passage supports the claim and assesses reasoning. Human review covers disagreements, consequential claims and a sample of the remainder. A fabricated source or material calculation error fails the answer regardless of its weighted score.

Track Recall@K, MRR and nDCG on labeled evidence, plus task completion, tool selection, timeouts, latency, cache hits and cost per acceptable answer. Compare paired results by question category. Prefer the least expensive workflow that meets the quality requirement. Report ties and regressions explicitly. Set acceptance thresholds before inspecting final results.

| Test | Questions × configurations | Use |
|---|---:|---|
| Smoke | 3 × 3 = 9 | Check routing, evidence and arithmetic |
| Regression | 10 × 3 = 30 | Check material changes |
| Full | 30 × 3 = 90 | Milestone comparison after cost review |

Execution counts exclude judge calls. Estimate total spend from the smoke test and include judging before scheduling a full run.

## 10. Implementation and handoff

Each notebook should explain one concept, show a workflow, walk through a small example, validate the outcome and finish with takeaways and an exercise. Shared logic belongs in reusable modules. Keep architecture diagrams in the systemdesign folder.

| Notebook | Deliverable | Completion check |
|---|---|---|
| 01 | Public document ingestion | A cited passage survives re-ingestion without duplication |
| 02 | Hybrid retrieval and reranking | Compare ranked results with a labeled query |
| 03 | MCP client and discovery | Discover and call a local read-only tool |
| 04 | Research MCP servers | Resolve a filing and a knowledge passage |
| 05 | Tool gateway | Enforce role permissions, caching and timeouts |
| 06 | Company specialists | Produce four valid research packages from fixtures |
| 07 | Supervisor | Route single-company and comparative questions |
| 08 | Parallel execution | Collect selected branches despite a simulated timeout |
| 09 | State and memory | Resume a follow-up without stale assumptions |
| 10 | Planner–executor | Trace each requested comparison to the report |
| 11 | Product, pricing and volume | Reproduce break-even and capacity calculations |
| 12 | Customer evaluation | Explain an OCI decision and test weight sensitivity |
| 13 | Competitive response | Run one bounded move and three local scenarios |
| 14 | Validation | Detect unsupported citations and incorrect units |
| 15 | Cost and observability | Stop concurrent branches at a test budget |
| 16 | Optional A2A | Compare native and independent AMD fixture results |
| 17 | Integrated workflow | Complete the OCI example and a research-only query |
| 18 | Comparative benchmark | Deliver the 30-question dataset and paired scorecard |
| 19 | Streamlit dashboard | Show evidence, scenarios, progress, cost and quality |
| 20 | Capstone | Deliver executive research and engineering conclusions |

### First milestone

Use the OCI example as a low-cost acceptance test. Prepare dated NVIDIA, AMD and OCI evidence samples, a missing-price case and the illustrative arithmetic above. Verify that a follow-up changes only the relevant assumptions, a timeout produces a partial result and unsupported purchase predictions are withheld. Introduce live paid inference only after the spending gate is configured.

### Release checklist

- Publishable materials include a README, architecture and data-flow diagrams, notebooks, reusable modules, tests and setup instructions. Keep credentials and restricted source material out of the repository.
- The research report presents a company scorecard, feasible product and price thresholds, capacity constraints, NVIDIA responses, customer implications, scenarios, sources and unresolved questions.
- The engineering report presents comparable results, failed cases, cost and latency by workflow, and a routing recommendation for each question category.
- The dashboard distinguishes observed evidence, derived calculations and hypothetical inputs. Users can inspect a claim’s source and see the spending limit before a run.

This document specifies the intended system. Implementation, market research, benchmark measurements and publication remain future work.
