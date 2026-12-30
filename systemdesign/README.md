# MAMR (Multi Agent Market Researcher) architecture diagrams

Each diagram links to its notebook and editable Mermaid source. Notebook outputs remain reproducible. The final diagram summarizes both public research paths.

## 02C 3C Commercial Event Reconciliation and Temporal Reasoning

[Mermaid source](02C_3C_Commercial_Event_Reconciliation_and_Temporal_Reasoning.mmd) and [notebook](../notebooks/01_Knowledge_Foundation/02C_3C_Commercial_Event_Reconciliation_and_Temporal_Reasoning.ipynb)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	specialist(specialist)
	collect(collect)
	planner(planner)
	executor(executor)
	validator(validator)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	collect --> planner;
	executor --> validator;
	planner --> executor;
	specialist --> collect;
	supervisor -.-> collect;
	supervisor -.-> specialist;
	validator --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 03A 2 Hybrid Financial Agent

[Mermaid source](03A_2_Hybrid_Financial_Agent.mmd) and [notebook](../notebooks/03_MultiAgent_Orchestration/03A_2_Hybrid_Financial_Agent.ipynb)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	ground(ground)
	select(select)
	tools(tools<hr/><small><em>__tools = get_financial_metric, get_financial_history, calculate_growth, calculate_financial_ratio, calculate_ttm, verify_financial_evidence</em></small>)
	observe(observe)
	finish(finish)
	__end__([<p>__end__</p>]):::last
	__start__ --> ground;
	ground -.-> finish;
	ground -.-> select;
	observe -.-> finish;
	observe -.-> select;
	observe -.-> tools;
	select -.-> tools;
	tools --> observe;
	finish --> __end__;
	select -. &nbsp;retry&nbsp; .-> select;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 03B Financial Supervisor and Parallel Specialists

[Mermaid source](03B_Financial_Supervisor_and_Parallel_Specialists.mmd) and [notebook](../notebooks/03_MultiAgent_Orchestration/03B_Financial_Supervisor_and_Parallel_Specialists.ipynb)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	collect(collect)
	NVDA(NVDA)
	AMD(AMD)
	GOOGL(GOOGL)
	ARM(ARM)
	__end__([<p>__end__</p>]):::last
	AMD --> collect;
	ARM --> collect;
	GOOGL --> collect;
	NVDA --> collect;
	__start__ --> supervisor;
	supervisor -.-> AMD;
	supervisor -.-> ARM;
	supervisor -.-> GOOGL;
	supervisor -.-> NVDA;
	supervisor -.-> collect;
	collect --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 03C Planner Executor and Financial Report Validation

[Mermaid source](03C_Planner_Executor_and_Financial_Report_Validation.mmd) and [notebook](../notebooks/03_MultiAgent_Orchestration/03C_Planner_Executor_and_Financial_Report_Validation.ipynb)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	executor(executor)
	validator(validator)
	release(release)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor --> validator;
	planner --> executor;
	validator --> release;
	release --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 03D End to End Multi Agent Financial Research

[Mermaid source](03D_End_to_End_Multi_Agent_Financial_Research.mmd) and [notebook](../notebooks/03_MultiAgent_Orchestration/03D_End_to_End_Multi_Agent_Financial_Research.ipynb)

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	research(research)
	planner(planner)
	executor(executor)
	writer(writer)
	validator(validator)
	correction(correction)
	approve(approve)
	partial(partial)
	reject(reject)
	clarify(clarify)
	__end__([<p>__end__</p>]):::last
	__start__ --> research;
	correction --> writer;
	executor -.-> validator;
	executor -.-> writer;
	planner --> executor;
	research --> planner;
	validator -.-> approve;
	validator -.-> clarify;
	validator -. &nbsp;correct&nbsp; .-> correction;
	validator -.-> partial;
	validator -.-> reject;
	writer --> validator;
	approve --> __end__;
	clarify --> __end__;
	partial --> __end__;
	reject --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## 04 Competitive Research

[Mermaid source](04_Competitive_Research.mmd) and [notebook](../notebooks/04_Strategic_Intelligence/04_Multi_Agent_Financial_Analysis.ipynb)

```mermaid
flowchart TD
    Q[Executive question] --> S{Request type}
    S -->|Fiscal lookup| L[Qwen3 4B supervisor]
    S -->|Competitive research| P[Qwen3 4B planner]
    P --> V{Plan valid?}
    V -->|No| F[Use authorized tasks]
    V -->|Yes| A[Dispatch required specialists]
    F --> A
    L --> A
    A --> NVDA[NVIDIA]
    A --> AMD[AMD]
    A --> GOOGL[Alphabet]
    A --> ARM[Arm]
    X[Exa discovery] --> H[Local filing extracts and source dates]
    H --> D[(DuckDB)]
    C[Issuer product announcements] --> R[ChromaDB and BM25]
    D --> T[LangChain evidence tools]
    R --> T
    T -.-> A
    NVDA --> E[Financial executor]
    AMD --> E
    GOOGL --> E
    ARM --> E
    E -->|Lookup| W[Qwen3 8B sentence selection]
    E -->|Research| B[Evidence-bound calculations and answers]
    W --> G[Replay and validation]
    B --> G
    G --> U[Release supported claims and disclose gaps]
    G -.->|One writer correction on lookup| W
    G -.-> LS[Local LangSmith trace]
```
