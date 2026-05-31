import os
import datetime
import requests
import gradio as gr

from dotenv import load_dotenv
from typing import Annotated, TypedDict, Literal

from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage, BaseMessage
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# ─────────────────────────────────────────────────────────────
# 1. ENVIRONMENT / API KEYS
# ─────────────────────────────────────────────────────────────
load_dotenv()

GROQ_API_KEY         = os.getenv("groq_key")
TAVILY_API_KEY       = os.getenv("tavily")
OPENWEATHER_API_KEY  = os.getenv("openweather")
EXCHANGERATE_API_KEY = os.getenv("exchangerate")

# ─────────────────────────────────────────────────────────────
# 2. TOOL DEFINITIONS
# ─────────────────────────────────────────────────────────────

@tool
def tavily_search(query: str) -> str:
    """
    Search the web for real-time travel information using Tavily Search API.
    Use this for: travel tips, visa requirements, top attractions, hotels,
    flights, and any destination-specific information.

    Args:
        query: Natural language search query about travel.

    Returns:
        Summarised search results as a string.
    """
    url = "https://api.tavily.com/search"
    headers = {"Content-Type": "application/json"}
    payload = {
        "api_key": TAVILY_API_KEY,
        "query": query,
        "search_depth": "basic",
        "max_results": 5,
        "include_answer": True,
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("answer"):
            return f"Search Answer: {data['answer']}\n\nTop Sources:\n" + "\n".join(
                f"- {r['title']}: {r['content'][:200]}..."
                for r in data.get("results", [])[:3]
            )
        results = data.get("results", [])
        if not results:
            return "No results found."
        return "\n\n".join(
            f"[{r['title']}]\n{r['content'][:300]}..."
            for r in results[:4]
        )
    except Exception as e:
        return f"Tavily search error: {e}. (Check your TAVILY_API_KEY)"


@tool
def get_weather(city: str) -> str:
    """
    Fetch current weather and a 3-day forecast for a travel destination.
    Use this when the user asks about weather conditions before travelling.

    Args:
        city: Name of the city / destination (e.g. "Paris", "Tokyo", "Dubai").

    Returns:
        Current weather conditions and short forecast as a string.
    """
    base = "https://api.openweathermap.org/data/2.5"
    params = {"q": city, "appid": OPENWEATHER_API_KEY, "units": "metric"}
    try:
        cur  = requests.get(f"{base}/weather",  params=params, timeout=8)
        fore = requests.get(f"{base}/forecast", params=params, timeout=8)
        cur.raise_for_status()
        c = cur.json()
        temp       = c["main"]["temp"]
        feels_like = c["main"]["feels_like"]
        humidity   = c["main"]["humidity"]
        desc       = c["weather"][0]["description"].capitalize()
        wind       = c["wind"]["speed"]

        result = (
            f"Weather in {city.title()}:\n"
            f"  Condition : {desc}\n"
            f"  Temperature: {temp}°C (feels like {feels_like}°C)\n"
            f"  Humidity  : {humidity}%\n"
            f"  Wind Speed: {wind} m/s\n"
        )
        if fore.ok:
            f_data = fore.json()
            result += "\n3-Day Forecast:\n"
            seen = set()
            for item in f_data["list"]:
                date = item["dt_txt"].split(" ")[0]
                if date not in seen and len(seen) < 3:
                    seen.add(date)
                    t = item["main"]["temp"]
                    d = item["weather"][0]["description"].capitalize()
                    result += f"  {date}: {t}°C, {d}\n"
        return result
    except Exception as e:
        return f"Weather fetch error: {e}. (Check OPENWEATHER_API_KEY)"


@tool
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Convert an amount from one currency to another using live exchange rates.
    Essential for travel budgeting.

    Args:
        amount       : The monetary amount to convert (e.g. 500).
        from_currency: ISO 4217 source currency code (e.g. "USD", "PKR", "GBP").
        to_currency  : ISO 4217 target currency code (e.g. "EUR", "JPY", "AED").

    Returns:
        Converted amount with exchange rate details.
    """
    url = f"https://v6.exchangerate-api.com/v6/{EXCHANGERATE_API_KEY}/pair/{from_currency.upper()}/{to_currency.upper()}/{amount}"
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        if data.get("result") == "success":
            rate      = data["conversion_rate"]
            converted = data["conversion_result"]
            return (
                f"Currency Conversion:\n"
                f"  {amount} {from_currency.upper()} = {converted:.2f} {to_currency.upper()}\n"
                f"  Exchange Rate: 1 {from_currency.upper()} = {rate} {to_currency.upper()}\n"
                f"  (Rates updated: {data.get('time_last_update_utc','N/A')})"
            )
        return f"Conversion failed: {data.get('error-type','unknown error')}"
    except Exception as e:
        return f"Currency conversion error: {e}. (Check EXCHANGERATE_API_KEY)"


@tool
def trip_cost_calculator(
    destination: str,
    num_days: int,
    num_travelers: int,
    budget_level: str = "medium"
) -> str:
    """
    Estimate the total cost of a trip based on destination, duration, and budget.
    This is a custom calculation tool — no external API needed.

    Args:
        destination  : Travel destination name.
        num_days     : Number of days for the trip.
        num_travelers: Number of travelers.
        budget_level : "budget", "medium", or "luxury".

    Returns:
        Itemised cost breakdown as a string.
    """
    tiers = {
        "budget" : {"hotel": 40,  "food": 20,  "transport": 15, "activities": 10},
        "medium" : {"hotel": 120, "food": 50,  "transport": 30, "activities": 30},
        "luxury" : {"hotel": 350, "food": 150, "transport": 80, "activities": 100},
    }
    level = budget_level.lower() if budget_level.lower() in tiers else "medium"
    costs = tiers[level]

    hotel_total      = costs["hotel"]      * num_days * num_travelers
    food_total       = costs["food"]       * num_days * num_travelers
    transport_total  = costs["transport"]  * num_days * num_travelers
    activities_total = costs["activities"] * num_days * num_travelers
    flight_est       = 400 * num_travelers
    grand_total      = hotel_total + food_total + transport_total + activities_total + flight_est

    return (
        f"Trip Cost Estimate for {destination} ({level.capitalize()} Budget):\n"
        f"  Travelers : {num_travelers} person(s)\n"
        f"  Duration  : {num_days} day(s)\n"
        f"  ─────────────────────────────\n"
        f"  Flights   : ${flight_est:,.0f}  (estimated round-trip)\n"
        f"  Hotel     : ${hotel_total:,.0f}  (${costs['hotel']}/night × {num_days}d × {num_travelers}p)\n"
        f"  Food      : ${food_total:,.0f}  (${costs['food']}/day × {num_days}d × {num_travelers}p)\n"
        f"  Local Trans: ${transport_total:,.0f}\n"
        f"  Activities: ${activities_total:,.0f}\n"
        f"  ─────────────────────────────\n"
        f"  TOTAL EST : ${grand_total:,.0f} USD\n"
        f"  Per person: ${grand_total/num_travelers:,.0f} USD\n"
        f"  (Note: Estimates only. Prices vary by season and availability.)"
    )


@tool
def travel_date_planner(
    departure_date: str,
    trip_duration_days: int,
    timezone_offset: int = 0
) -> str:
    """
    Calculate travel dates, return date, days until departure, and packing reminders.
    Use when users mention specific travel dates or ask about trip planning timeline.

    Args:
        departure_date    : Departure date in YYYY-MM-DD format.
        trip_duration_days: Number of days at the destination.
        timezone_offset   : UTC offset of destination (e.g. +5 for PKT, -5 for EST).

    Returns:
        Full date plan with countdown and packing reminders.
    """
    try:
        depart        = datetime.datetime.strptime(departure_date, "%Y-%m-%d").date()
        today         = datetime.date.today()
        return_date   = depart + datetime.timedelta(days=trip_duration_days)
        days_until    = (depart - today).days
        dest_time_now = datetime.datetime.utcnow() + datetime.timedelta(hours=timezone_offset)

        reminders = []
        if days_until > 30:
            reminders += ["Book flights now for best prices", "Apply for visa if required"]
        elif days_until > 14:
            reminders += ["Book accommodation", "Check travel insurance"]
        elif days_until > 7:
            reminders += ["Confirm all bookings", "Notify bank of travel", "Start packing"]
        elif days_until > 0:
            reminders += ["Complete packing", "Check-in online", "Carry all documents"]
        elif days_until == 0:
            reminders += ["Today is departure day! Safe travels!"]
        else:
            reminders += ["This date is in the past — did you mean a future date?"]

        return (
            f"Travel Date Plan:\n"
            f"  Departure  : {depart.strftime('%A, %d %B %Y')}\n"
            f"  Return     : {return_date.strftime('%A, %d %B %Y')}\n"
            f"  Duration   : {trip_duration_days} day(s)\n"
            f"  Days Until : {days_until} day(s) from today ({today})\n"
            f"  Dest. Time : {dest_time_now.strftime('%H:%M')} (UTC{'+' if timezone_offset>=0 else ''}{timezone_offset})\n"
            f"  ─────────────────────────────\n"
            f"  Reminders  :\n" +
            "".join(f"    ✓ {r}\n" for r in reminders)
        )
    except ValueError as e:
        return f"Date parsing error: {e}. Use YYYY-MM-DD format."


# ─────────────────────────────────────────────────────────────
# 3. STATE
# ─────────────────────────────────────────────────────────────
class TravelAgentState(TypedDict):
    """
    The graph state object passed between every node.
    messages uses add_messages reducer — appends, never overwrites.
    """
    messages: Annotated[list[BaseMessage], add_messages]


# ─────────────────────────────────────────────────────────────
# 4. LLM + TOOLS SETUP
# ─────────────────────────────────────────────────────────────
ALL_TOOLS = [
    tavily_search,
    get_weather,
    currency_converter,
    trip_cost_calculator,
    travel_date_planner,
]

llm = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    temperature=0.3,
)

llm_with_tools = llm.bind_tools(ALL_TOOLS)

# ─────────────────────────────────────────────────────────────
# 5. SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = SystemMessage(content="""
You are an expert AI Travel Agent with deep knowledge of destinations worldwide.
You help users plan trips, estimate costs, check weather, convert currencies, and
find travel information.

Your available tools:
1. tavily_search         – Real-time web search for travel info, flights, hotels, visa
2. get_weather           – Live weather & forecast for any destination
3. currency_converter    – Convert travel budgets between currencies
4. trip_cost_calculator  – Estimate full trip costs (flights, hotel, food, activities)
5. travel_date_planner   – Calculate trip dates and countdown reminders

Guidelines:
- Always use tools when the user asks for specific data (weather, prices).
- Combine multiple tools when needed (e.g., weather + cost + currency for full trip plan).
- Be friendly, enthusiastic, and helpful — like a seasoned travel consultant.
- Provide actionable advice along with tool results.
- Remember previous messages in the conversation to give context-aware answers.
""")

# ─────────────────────────────────────────────────────────────
# 6. GRAPH NODES
# ─────────────────────────────────────────────────────────────
def agent_node(state: TravelAgentState) -> dict:
    """
    Main reasoning node. Prepends system prompt, calls LLM, returns response.
    LLM either replies directly or embeds tool_calls for the next node.
    """
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(ALL_TOOLS)


# ─────────────────────────────────────────────────────────────
# 7. CONDITIONAL ROUTING
# ─────────────────────────────────────────────────────────────
def should_use_tools(state: TravelAgentState) -> Literal["tools", "__end__"]:
    """
    If last AIMessage has tool_calls → route to tools node.
    Otherwise → END and return final reply to user.
    """
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "__end__"


# ─────────────────────────────────────────────────────────────
# 8. BUILD LANGGRAPH GRAPH
#
#    Flow: START → agent → [tools → agent] loop → END
# ─────────────────────────────────────────────────────────────
memory  = MemorySaver()
builder = StateGraph(TravelAgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.set_entry_point("agent")

builder.add_conditional_edges(
    "agent",
    should_use_tools,
    {"tools": "tools", "__end__": END},
)

builder.add_edge("tools", "agent")

graph = builder.compile(checkpointer=memory)

# ─────────────────────────────────────────────────────────────
# 9. AGENT RUNNER
# ─────────────────────────────────────────────────────────────
def run_travel_agent(user_message: str, chat_history: list, thread_id: str):
    if not user_message.strip():
        return "", chat_history

    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    ai_response = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            ai_response = msg.content
            break

    if not ai_response:
        ai_response = "I couldn't generate a response. Please try again."

    chat_history.append((user_message, ai_response))
    return "", chat_history


# ─────────────────────────────────────────────────────────────
# 10. GRADIO UI
# ─────────────────────────────────────────────────────────────
EXAMPLE_PROMPTS = [
    "🗼 Plan a 7-day trip to Tokyo for 2 people, medium budget",
    "🌤️ What's the weather like in Dubai right now?",
    "💱 Convert 1000 USD to Japanese Yen",
    "🏝️ Estimate cost of 5-day luxury trip to Maldives for 2",
    "📅 I'm leaving for Istanbul on 2025-08-15 for 10 days",
    "🗺️ Tell me about Paris — history, culture, attractions",
]

DEST_IMAGES = [
    ("https://images.unsplash.com/photo-1540959733332-eab4deabeeaf?w=400&q=80", "🇯🇵 Tokyo"),
    ("https://images.unsplash.com/photo-1512453979798-5ea266f8880c?w=400&q=80", "🇦🇪 Dubai"),
    ("https://images.unsplash.com/photo-1502602898657-3e91760cbb34?w=400&q=80", "🇫🇷 Paris"),
    ("https://images.unsplash.com/photo-1506973035872-a4ec16b8e8d9?w=400&q=80", "🇹🇷 Istanbul"),
]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=DM+Sans:wght@300;400;500&display=swap');

:root {
  --sky: #0ea5e9;
  --sky-dark: #0369a1;
  --gold: #f59e0b;
  --night: #0a0f1e;
  --navy: #0f172a;
  --card: #1e293b;
  --border: rgba(14,165,233,0.2);
  --text: #e2e8f0;
  --muted: #94a3b8;
}

body, .gradio-container {
  background: var(--night) !important;
  font-family: 'DM Sans', sans-serif !important;
  color: var(--text) !important;
}

.hero-wrap {
  background: linear-gradient(135deg, #0c1a35, #0a0f1e);
  border: 1px solid var(--border);
  border-radius: 20px;
  overflow: hidden;
  margin-bottom: 16px;
  padding: 32px 36px;
  text-align: center;
  position: relative;
}
.hero-wrap::after {
  content: '✈';
  position: absolute;
  font-size: 7rem;
  opacity: 0.04;
  right: 36px; top: 50%;
  transform: translateY(-50%);
  color: var(--sky);
  pointer-events: none;
}
.hero-title {
  font-family: 'Playfair Display', serif;
  font-size: 2.4rem;
  font-weight: 700;
  background: linear-gradient(135deg, #ffffff, var(--sky), var(--gold));
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  margin: 0 0 8px;
}
.hero-sub {
  color: var(--muted);
  font-size: 0.95rem;
  margin: 0 0 18px;
}
.badge-row { display: flex; gap: 7px; justify-content: center; flex-wrap: wrap; }
.badge {
  background: rgba(14,165,233,0.12);
  border: 1px solid rgba(14,165,233,0.3);
  color: var(--sky);
  padding: 4px 11px;
  border-radius: 20px;
  font-size: 0.73rem;
  font-weight: 500;
}
.badge.gold {
  background: rgba(245,158,11,0.1);
  border-color: rgba(245,158,11,0.3);
  color: var(--gold);
}

.stats-bar {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin-bottom: 16px;
}
.stat-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  text-align: center;
}
.stat-num { font-family: 'Playfair Display', serif; font-size: 1.6rem; color: var(--sky); }
.stat-num.gold { color: var(--gold); }
.stat-label { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; margin-top: 3px; }

.dest-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin-bottom: 18px;
}
.dest-card {
  border-radius: 12px;
  overflow: hidden;
  position: relative;
  height: 85px;
  border: 1px solid var(--border);
}
.dest-card img {
  width: 100%; height: 100%;
  object-fit: cover;
  filter: brightness(0.55) saturate(1.2);
  transition: all .4s;
}
.dest-card:hover img { filter: brightness(0.75) saturate(1.4); transform: scale(1.06); }
.dest-card-label {
  position: absolute;
  bottom: 7px; left: 9px;
  color: white;
  font-size: 0.73rem;
  font-weight: 500;
  text-shadow: 0 1px 4px rgba(0,0,0,.8);
}

.chatbot {
  background: var(--card) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
}
.message.user {
  background: rgba(14,165,233,0.14) !important;
  border: 1px solid rgba(14,165,233,0.25) !important;
  border-radius: 14px 14px 4px 14px !important;
}
.message.bot {
  background: rgba(30,41,59,.9) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px 14px 14px 4px !important;
}

textarea {
  background: var(--card) !important;
  border: 1.5px solid var(--border) !important;
  border-radius: 14px !important;
  color: var(--text) !important;
  font-size: 1rem !important;
  padding: 14px !important;
  min-height: 90px !important;
}
textarea:focus {
  border-color: var(--sky) !important;
  box-shadow: 0 0 0 3px rgba(14,165,233,.1) !important;
}
textarea::placeholder { color: var(--muted) !important; }

.send-btn {
  background: linear-gradient(135deg, var(--sky-dark), var(--sky)) !important;
  border: none !important;
  border-radius: 12px !important;
  color: white !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 14px rgba(14,165,233,.3) !important;
  transition: all .2s !important;
}
.send-btn:hover { transform: translateY(-1px) !important; box-shadow: 0 6px 20px rgba(14,165,233,.45) !important; }

.clear-btn {
  background: rgba(239,68,68,.1) !important;
  border: 1px solid rgba(239,68,68,.3) !important;
  border-radius: 12px !important;
  color: #f87171 !important;
  transition: all .2s !important;
}
.clear-btn:hover { background: rgba(239,68,68,.2) !important; }

.side-panel {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 18px;
}

.prompt-btn button {
  background: rgba(14,165,233,.06) !important;
  border: 1px solid rgba(14,165,233,.2) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-size: 0.78rem !important;
  text-align: left !important;
  padding: 7px 11px !important;
  transition: all .2s !important;
  width: 100% !important;
  margin-bottom: 5px !important;
}
.prompt-btn button:hover {
  background: rgba(14,165,233,.15) !important;
  border-color: var(--sky) !important;
  transform: translateX(3px) !important;
}

table { width: 100% !important; border-collapse: collapse !important; }
th {
  color: var(--sky) !important;
  font-size: 0.72rem !important;
  text-transform: uppercase !important;
  letter-spacing: .7px !important;
  padding: 5px 7px !important;
  border-bottom: 1px solid var(--border) !important;
}
td {
  color: var(--text) !important;
  font-size: 0.8rem !important;
  padding: 6px 7px !important;
  border-bottom: 1px solid rgba(255,255,255,.04) !important;
}

.workflow-box {
  background: rgba(14,165,233,.05);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px;
  font-size: 0.72rem;
  color: var(--sky);
  text-align: center;
  margin-top: 12px;
  line-height: 1.9;
}
.mem-box {
  margin-top: 12px;
  padding: 11px;
  background: rgba(14,165,233,.06);
  border-radius: 10px;
  border: 1px solid rgba(14,165,233,.15);
}

label { color: var(--muted) !important; font-size: 0.8rem !important; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--navy); }
::-webkit-scrollbar-thumb { background: rgba(14,165,233,.3); border-radius: 10px; }
"""


def create_gradio_app():
    with gr.Blocks(title="✈️ AI Travel Agent") as demo:
        demo.css = CSS

        # Hero
        gr.HTML("""
        <div class="hero-wrap">
          <div class="hero-title">✈ AI Travel Agent</div>
          <p class="hero-sub">Your intelligent companion for planning perfect journeys around the world</p>
          <div class="badge-row">
            <span class="badge">🔗 LangGraph Workflow</span>
            <span class="badge">🧠 Memory & Checkpointing</span>
            <span class="badge gold">⚡ Groq · Llama 3.3 70B</span>
            <span class="badge">🛠 5 Integrated Tools</span>
            <span class="badge">🎓 AI Bootcamp Project</span>
          </div>
        </div>
        """)

        # Stats
        gr.HTML("""
        <div class="stats-bar">
          <div class="stat-card"><div class="stat-num">5</div><div class="stat-label">AI Tools Active</div></div>
          <div class="stat-card"><div class="stat-num gold">3</div><div class="stat-label">External APIs</div></div>
          <div class="stat-card"><div class="stat-num">∞</div><div class="stat-label">Turn Memory</div></div>
        </div>
        """)

        # Destination images
        gr.HTML(
            '<div class="dest-strip">'
            + "".join(
                f'<div class="dest-card"><img src="{url}" loading="lazy"/>'
                f'<div class="dest-card-label">{label}</div></div>'
                for url, label in DEST_IMAGES
            )
            + "</div>"
        )

        thread_id_state = gr.State(
            value=lambda: f"session_{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        )

        with gr.Row(equal_height=False):

            # Left: Chat
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=440,
                    show_label=True,
                    avatar_images=(
                        None,
                        "https://em-content.zobj.net/source/apple/354/airplane_2708-fe0f.png",
                    ),
                )
                msg_box = gr.Textbox(
                    placeholder="Where do you want to go? Ask about destinations, weather, costs, visa, flights, hotels…",
                    label="Your message to the Travel Agent",
                    lines=3,
                    max_lines=6,
                )
                with gr.Row():
                    send_btn  = gr.Button("Send  ✈️", variant="primary", scale=3, elem_classes=["send-btn"])
                    clear_btn = gr.Button("🗑 Clear", scale=1, elem_classes=["clear-btn"])

            # Right: Info panel
            with gr.Column(scale=1, elem_classes=["side-panel"]):
                gr.Markdown("### 🚀 Quick Prompts")
                for prompt in EXAMPLE_PROMPTS:
                    b = gr.Button(prompt, elem_classes=["prompt-btn"])
                    b.click(fn=lambda p=prompt: p, outputs=msg_box)

                gr.HTML("""
                <div style="border-top:1px solid rgba(14,165,233,.15);margin:14px 0 12px;"></div>
                <h3 style="font-family:'Playfair Display',serif;color:#0ea5e9;font-size:1rem;margin:0 0 10px;">🛠 Active Tools</h3>
                <table>
                  <tr><th>Tool</th><th>Type</th></tr>
                  <tr><td>🔍 Tavily Search</td><td style="color:#f59e0b">External API</td></tr>
                  <tr><td>🌤 OpenWeatherMap</td><td style="color:#f59e0b">External API</td></tr>
                  <tr><td>💱 ExchangeRate</td><td style="color:#f59e0b">External API</td></tr>
                  <tr><td>🧮 Cost Calculator</td><td style="color:#34d399">Custom Python</td></tr>
                  <tr><td>📅 Date Planner</td><td style="color:#34d399">Custom Python</td></tr>
                </table>
                <div class="workflow-box">
                  <div style="color:#94a3b8;font-size:0.68rem;margin-bottom:4px;">LangGraph Flow</div>
                  START<br>↓<br>
                  <span style="color:#fff">agent_node</span><br>
                  ↙&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↘<br>
                  <span style="color:#f59e0b">tools</span>&nbsp;&nbsp;<span style="color:#34d399">END</span><br>
                  ↓<br>
                  <span style="color:#64748b">← loop back</span>
                </div>
                <div class="mem-box">
                  <div style="color:#0ea5e9;font-size:0.8rem;font-weight:600;margin-bottom:4px;">🧠 Session Memory</div>
                  <div style="color:#94a3b8;font-size:0.74rem;line-height:1.5;">
                    Unique <code style="background:rgba(255,255,255,.08);padding:1px 5px;border-radius:4px;">thread_id</code>
                    per session. Full conversation persisted via LangGraph checkpointing.
                  </div>
                </div>
                """)

        # Event bindings
        send_btn.click(
            fn=run_travel_agent,
            inputs=[msg_box, chatbot, thread_id_state],
            outputs=[msg_box, chatbot],
        )
        msg_box.submit(
            fn=run_travel_agent,
            inputs=[msg_box, chatbot, thread_id_state],
            outputs=[msg_box, chatbot],
        )
        clear_btn.click(fn=lambda: ([], ""), outputs=[chatbot, msg_box])

        # Footer
        gr.HTML("""
        <div style="text-align:center;margin-top:18px;padding-top:14px;border-top:1px solid rgba(14,165,233,.1);">
          <span style="color:#475569;font-size:0.76rem;">Built with </span>
          <span style="color:#0ea5e9;font-size:0.76rem;font-weight:600;">LangGraph · Groq (Llama 3.3 70B) · Gradio</span>
          <span style="color:#475569;font-size:0.76rem;"> · AI Bootcamp Assignment 3</span>
        </div>
        """)

    return demo


# ─────────────────────────────────────────────────────────────
# 11. LAUNCH
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = create_gradio_app()
    app.launch(share=True)
