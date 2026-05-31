This project implements an AI Travel Agent that helps users research destinations, check live weather, estimate trip budgets, and refine itineraries in a multi‑turn conversation. The assistant remembers previous turns and uses multiple tools behind the scenes to ground its answers in real data.

Tools Used
The assistant is built around a LangGraph workflow with multiple tools:

Tavily Search Tool – retrieves web search results tailored for LLMs (e.g., top attractions, visa info, best time to visit).

OpenWeatherMap Tool – returns current/forecast weather for a destination city.

Exchange Rate Tool – retrieves FX rates to estimate costs in the user’s home currency.

Custom Python Cost Calculator – computes approximate trip cost based on days, travelers, and spending levels.

Custom Date Planner Tool – helps reason about dates, durations, and best travel windows.

These are exposed to the model via LangGraph’s ToolNode, and the graph routes tool calls automatically based on the user’s request.

APIs Integrated
Tavily Search API – for real‑time web search and travel‑related information.

OpenWeatherMap API – for location‑specific weather conditions and forecasts.

Exchange Rate API – for currency conversion and budget estimation in different currencies.

API keys are loaded from environment variables

The state contains:

messages, trip_preferences, tool_results (search, weather, cost).

Nodes

Planner / MainAgent Node

LLM node that reads the latest user message and current state.

Decides whether tools are needed and which ones (e.g., “search + weather”, or “cost_calculator only”).

Updates trip_preferences when detecting new information (destination, dates, budget).

If tools_needed is True in state, route to ToolNode.

If no tools are required, route directly to FinalResponder.

ToolNode → FinalResponder

FinalResponder → End of turn (state is checkpointed).

This satisfies the requirement to demonstrate: user input processing, tool selection, tool execution, returning tool results, and final response generation.

Memory Implementation
The notebook configures LangGraph checkpointing to provide conversational memory.

How to Run the Application
These steps assume you export the notebook logic into a Python script or run it inside a notebook environment.

Challenges Faced : API integration and rate limits, Tool orchestration complexity, UI/UX polish
Future Improvements
Adding relevent tools and Extensions 
Hotel and flight APIs
Caching tool results
Adding fall back methods
Integrate real flight/hotel APIs to show rough price ranges and availability instead of generic estimates.
Using specialized models for specific purpose e.g Translator , image generator