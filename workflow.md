             ┌────────────────────────────────────┐
             │            User (Gradio)           │
             │  - Enters travel-related prompts   │
             └────────────────────────────────────┘
                           │
                           ▼
             ┌────────────────────────────────────┐
             │        Gradio Chat Handler         │
             │  - Adds user msg to history        │
             │  - Attaches thread_id              │
             │  - Calls LangGraph graph.invoke    │
             └────────────────────────────────────┘
                           │
                           ▼
             ┌────────────────────────────────────┐
             │          Planner Node              │
             │  - LLM reads messages + state      │
             │  - Updates trip_preferences        │
             │  - Decides tools_needed +          │
             │    requested_tools                 │
             └────────────────────────────────────┘
                     │              │
          tools_needed? YES         │ NO
                     │              │
                     ▼              ▼
       ┌───────────────────┐   ┌────────────────────┐
       │     Tool Node     │   │  FinalResponder     │
       │ - Tavily          │   │      Node           │
       │ - OpenWeather     │   │ - LLM uses          │
       │ - Exchange Rate   │   │   messages +        │
       │ - Cost Calculator │   │   trip_preferences  │
       │ - Updates         │   │   + tool_results    │
       │   tool_results    │   │ - Generates final   │
       └───────────────────┘   │   reply             │
                  │            └────────────────────┘
                  ▼                     │
         ┌────────────────────┐         │
         │ FinalResponder Node│◄────────┘
         └────────────────────┘
                  │
                  ▼
     ┌───────────────────────────────┐
     │ LangGraph Checkpointer        │
     │ - Saves TravelState           │
     │   (messages, preferences,     │
     │    tool_results) by thread_id │
     └───────────────────────────────┘
                  │
                  ▼
     ┌───────────────────────────────┐
     │ Gradio UI Updates             │
     │ - Displays assistant reply    │
     │ - Shows optional tool usage   │
     │   and reasoning              │
     └───────────────────────────────┘