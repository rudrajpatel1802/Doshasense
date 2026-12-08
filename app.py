"""
DoshaSense — Ayurvedic constitution (Prakriti) finder
Built with Streamlit + scikit-learn Random Forest
"""

import streamlit as st
import numpy as np
import pickle
import os
import html

# ─── Auto-train if model missing ──────────────────────────────────────────────
if not os.path.exists("model/prakriti_model.pkl"):
    with st.spinner("🌱 Training Prakriti model for the first time…"):
        import train_model
        train_model.train_and_save()

with open("model/prakriti_model.pkl", "rb") as f:
    MODEL = pickle.load(f)

APP_NAME = "DoshaSense"
APP_TAGLINE = "Discover your Ayurvedic constitution in 15 questions"

# ─── Constants ────────────────────────────────────────────────────────────────
PRAKRITI_LABELS = ["Vata", "Pitta", "Kapha"]

PRAKRITI_INFO = {
    "Vata": {
        "emoji": "🌬️",
        "element": "Air & Space",
        "color": "#8B7FD4",
        "traits": "Creative, enthusiastic, quick-thinking, light, flexible",
        "qualities": "Dry, light, cold, rough, mobile, subtle",
        "description": (
            "Vata types are energetic and creative with quick minds. "
            "They tend to be slender, move fast, and think fast — but can become "
            "anxious or scattered when out of balance."
        ),
    },
    "Pitta": {
        "emoji": "🔥",
        "element": "Fire & Water",
        "color": "#E07B54",
        "traits": "Focused, determined, intelligent, organized, confident",
        "qualities": "Hot, sharp, light, oily, mobile, liquid",
        "description": (
            "Pitta types are natural leaders with sharp intellects and strong "
            "digestion. They are goal-oriented and passionate, but can become "
            "irritable or inflammatory when imbalanced."
        ),
    },
    "Kapha": {
        "emoji": "🌊",
        "element": "Earth & Water",
        "color": "#5B9E6E",
        "traits": "Calm, loving, patient, loyal, strong, nurturing",
        "qualities": "Heavy, slow, cold, oily, smooth, dense",
        "description": (
            "Kapha types are grounded, stable and nurturing with excellent stamina. "
            "They are loyal and compassionate, but can become lethargic or resistant "
            "to change when out of balance."
        ),
    },
}

DIET_SUGGESTIONS = {
    "Vata": {
        "principle": "Warm, moist, nourishing, and grounding foods",
        "favor": [
            "🍚 Warm cooked grains — rice, oatmeal, wheat",
            "🥣 Soups and stews with ghee or olive oil",
            "🧄 Root vegetables — carrots, beets, sweet potatoes",
            "🥛 Warm milk with turmeric and honey",
            "🫚 Healthy fats — avocado, sesame oil, ghee",
            "🍯 Sweet, sour, and salty tastes",
            "🌰 Soaked nuts — almonds, cashews, walnuts",
            "🍌 Sweet ripe fruits — bananas, mangoes, dates",
        ],
        "avoid": [
            "🧊 Cold, raw, or dry foods",
            "🥤 Carbonated and iced drinks",
            "🫘 Raw salads and beans (can cause gas)",
            "☕ Excess caffeine and alcohol",
            "🍿 Dry snacks — crackers, chips, popcorn",
        ],
        "meal_tips": [
            "🕗 Eat at regular, consistent times",
            "🍽️ Eat three warm meals a day",
            "🌡️ Favor warm beverages — herbal teas, warm water",
            "🧘 Eat in a calm, settled environment",
            "🥄 Add warming spices: ginger, cinnamon, cardamom, cumin",
        ],
        "herbs": "Ashwagandha, Shatavari, Triphala, Ginger, Licorice",
    },
    "Pitta": {
        "principle": "Cool, fresh, and moderately heavy foods",
        "favor": [
            "🥗 Fresh salads with cooling vegetables",
            "🥒 Cucumber, zucchini, leafy greens",
            "🍎 Sweet fruits — apples, pears, grapes, pomegranate",
            "🌾 Barley, oats, basmati rice",
            "🧀 Cooling dairy — milk, ghee, coconut milk",
            "🫛 Legumes — mung beans, lentils, chickpeas",
            "🌿 Sweet, bitter, and astringent tastes",
            "🥥 Coconut water and coconut oil",
        ],
        "avoid": [
            "🌶️ Spicy and pungent foods — chillies, hot peppers",
            "🍟 Fried and oily foods",
            "☕ Excess caffeine, alcohol, and sour drinks",
            "🍋 Fermented, sour foods — vinegar, pickles",
            "🍔 Red meat and heavy proteins",
        ],
        "meal_tips": [
            "🌙 Don't skip meals — Pitta hunger is intense",
            "❄️ Allow food to cool slightly before eating",
            "🌿 Add cooling herbs: coriander, fennel, mint, turmeric",
            "😌 Eat without rushing or multitasking",
            "🥤 Drink room-temperature or cool water, not ice cold",
        ],
        "herbs": "Brahmi, Amalaki, Neem, Coriander, Shatavari",
    },
    "Kapha": {
        "principle": "Light, warm, dry, and stimulating foods",
        "favor": [
            "🌶️ Spicy and pungent foods to stoke digestion",
            "🥬 Light leafy greens — spinach, kale, arugula",
            "🍎 Light fruits — apples, pears, pomegranate, berries",
            "🌾 Light grains — barley, millet, buckwheat, rye",
            "🫛 Legumes — all beans and lentils",
            "🧅 Pungent vegetables — onions, radishes, leeks",
            "🍯 Pungent, bitter, and astringent tastes",
            "☕ Warming herbal teas — ginger, black pepper, tulsi",
        ],
        "avoid": [
            "🍰 Heavy, sweet, and oily foods",
            "🥛 Excess dairy — cheese, yogurt, ice cream",
            "🍝 Refined carbs — white bread, pasta, pastries",
            "🍬 Sugar and sugary drinks",
            "🥩 Heavy meats and fatty foods",
        ],
        "meal_tips": [
            "🌅 Eat largest meal at midday when digestion is strongest",
            "🚶 Light exercise before meals to stimulate appetite",
            "🧂 Use pungent spices freely: black pepper, ginger, mustard",
            "🍽️ Eat two meals daily — avoid frequent snacking",
            "🌡️ Favor warm, lightly cooked, and dry preparations",
        ],
        "herbs": "Trikatu, Guggulu, Triphala, Punarnava, Tulsi",
    },
}

# ─── Questions ────────────────────────────────────────────────────────────────
QUESTIONS = [
    {
        "key": "body_frame",
        "text": "🏃 How would you describe your body frame?",
        "options": [
            "Slim, light, hard to gain weight",
            "Medium, muscular, athletic build",
            "Large, heavy, easy to gain weight",
        ],
    },
    {
        "key": "skin_type",
        "text": "✋ What is your skin type like?",
        "options": [
            "Dry, rough, or flaky skin",
            "Oily, sensitive, prone to rashes or redness",
            "Thick, smooth, well-moisturized",
        ],
    },
    {
        "key": "hair_type",
        "text": "💇 How would you describe your hair?",
        "options": [
            "Dry, frizzy, thin, or coarse",
            "Fine, straight, early greying or thinning",
            "Thick, wavy, lustrous, and oily",
        ],
    },
    {
        "key": "appetite",
        "text": "🍽️ How is your appetite?",
        "options": [
            "Variable — sometimes hungry, sometimes not",
            "Strong and sharp — very irritable when hungry",
            "Slow and steady — can skip meals easily",
        ],
    },
    {
        "key": "digestion",
        "text": "🫃 How is your digestion typically?",
        "options": [
            "Irregular — prone to gas, bloating, constipation",
            "Quick and strong — prone to acidity or heartburn",
            "Slow and sluggish — feel heavy after meals",
        ],
    },
    {
        "key": "sleep_pattern",
        "text": "😴 Describe your typical sleep:",
        "options": [
            "Light, interrupted, hard to fall asleep (6–7 hrs)",
            "Moderate and sound (7–8 hrs)",
            "Deep, long, and heavy — hard to wake up (8–10 hrs)",
        ],
    },
    {
        "key": "energy_level",
        "text": "⚡ What is your energy level like?",
        "options": [
            "Comes in bursts — high then crashes",
            "Intense and focused but can burn out",
            "Steady and enduring through the day",
        ],
    },
    {
        "key": "temperament",
        "text": "🧠 How would you describe your temperament?",
        "options": [
            "Creative, enthusiastic, but anxious or scattered",
            "Ambitious, decisive, but can get irritable or critical",
            "Calm, patient, and loving but can be stubborn",
        ],
    },
    {
        "key": "memory",
        "text": "🧩 How is your memory?",
        "options": [
            "Quick to grasp but quick to forget",
            "Sharp, clear, and precise",
            "Slow to learn but retains for long",
        ],
    },
    {
        "key": "speech",
        "text": "💬 How do you typically speak?",
        "options": [
            "Fast, talkative, jump from topic to topic",
            "Precise, direct, sharp, and articulate",
            "Slow, measured, melodious, sometimes silent",
        ],
    },
    {
        "key": "weather_preference",
        "text": "🌤️ What weather do you prefer?",
        "options": [
            "Warm and humid — dislike cold and wind",
            "Cool — dislike heat, sun, and hot weather",
            "Warm and dry — dislike cold, damp, and cloudy days",
        ],
    },
    {
        "key": "thirst",
        "text": "💧 How is your thirst?",
        "options": [
            "Variable — sometimes forget to drink water",
            "Excessive — always thirsty",
            "Low — rarely feel thirsty",
        ],
    },
    {
        "key": "sweat",
        "text": "💦 How much do you sweat?",
        "options": [
            "Minimal sweating",
            "Profuse sweating, often with strong odour",
            "Moderate sweating",
        ],
    },
    {
        "key": "joints",
        "text": "🦴 How are your joints?",
        "options": [
            "Prominent, cracking, or popping joints",
            "Flexible and medium-sized",
            "Large, well-padded, stable joints",
        ],
    },
    {
        "key": "weight_tendency",
        "text": "⚖️ What is your weight tendency?",
        "options": [
            "Hard to gain weight, lose it quickly",
            "Moderate — gain and lose with relative ease",
            "Easy to gain weight, very hard to lose it",
        ],
    },
]

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_NAME} · Ayurvedic Prakriti Finder",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg: #FAF6EF;
    --surface: #FFFFFF;
    --ink: #24301F;
    --muted: #6B7466;
    --line: #E6DFD0;
    --sage: #4F7A5A;
    --sage-dark: #2F4F38;
    --sand: #F1E9D8;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea {
    font-family: 'Inter', system-ui, sans-serif !important;
}
.stApp { background: var(--bg); color: var(--ink); }
.block-container { max-width: 760px; padding-top: 2rem; padding-bottom: 5rem; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
h1, h2, h3, .serif { font-family: 'Fraunces', Georgia, serif !important; color: var(--ink); letter-spacing: -0.01em; }

/* Hero */
.hero { text-align: center; padding: 2.2rem 1rem 1.6rem; }
.hero .logo { display: inline-flex; align-items: center; justify-content: center; width: 56px; height: 56px;
    border-radius: 16px; background: var(--sage); font-size: 1.7rem; margin-bottom: 14px; }
.hero h1 { font-size: 2.6rem; margin: 0; font-weight: 700; }
.hero p { color: var(--muted); margin: 8px 0 0; font-size: 1.02rem; }

/* Chat bubbles */
.bubble { padding: 13px 18px; margin: 10px 0; max-width: 88%; font-size: 0.97rem; line-height: 1.6; }
.bubble.bot { background: var(--surface); border: 1px solid var(--line); border-radius: 18px 18px 18px 4px; }
.bubble.user { background: var(--sage); color: #fff; margin-left: auto; border-radius: 18px 18px 4px 18px; }

/* Cards */
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 20px 22px; margin: 12px 0; }
.card h4 { margin: 0 0 10px; font-size: 0.8rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); font-family: 'Inter' !important; }
.card .item { padding: 5px 0; font-size: 0.95rem; border-bottom: 1px dashed var(--line); }
.card .item:last-child { border-bottom: 0; }
.card.good { border-top: 4px solid var(--sage); }
.card.bad { border-top: 4px solid #C8674F; }

/* Result */
.result { border-radius: 24px; padding: 34px 26px; text-align: center; margin: 8px 0 18px; border: 1px solid var(--line); }
.result .emoji { font-size: 3.4rem; }
.result .label { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-top: 6px; }
.result h2 { font-size: 2.6rem; margin: 4px 0 2px; }
.result .sub { color: var(--muted); }
.result .desc { max-width: 520px; margin: 14px auto 0; font-size: .98rem; line-height: 1.65; }

/* Dosha bars */
.bar-row { display: flex; align-items: center; gap: 12px; margin: 10px 0; font-size: .95rem; }
.bar-row .name { width: 70px; font-weight: 600; }
.bar-row .track { flex: 1; height: 12px; background: var(--sand); border-radius: 99px; overflow: hidden; }
.bar-row .fill { height: 100%; border-radius: 99px; }
.bar-row .pct { width: 44px; text-align: right; font-weight: 600; }

/* Progress */
.stProgress > div > div > div > div { background: var(--sage) !important; }
.progress-text { font-size: .82rem; color: var(--muted); text-align: center; margin: 4px 0 14px; }

/* Buttons */
.stButton > button {
    border-radius: 14px; border: 1px solid var(--line); background: var(--surface); color: var(--ink);
    padding: 12px 18px; font-weight: 500; text-align: left; transition: all .15s ease;
}
.stButton > button:hover { border-color: var(--sage); color: var(--sage-dark); background: #F3F8F3; transform: translateY(-1px); }
.stButton > button[kind="primary"] { background: var(--sage); border-color: var(--sage); color: #fff; text-align: center; }
.stButton > button[kind="primary"]:hover { background: var(--sage-dark); color: #fff; }

.disclaimer { text-align: center; color: var(--muted); font-size: .78rem; margin-top: 2.5rem; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────
STATE_DEFAULTS = {
    "history": [],        # [{"role": "bot"|"user", "text": str}] shown during quiz
    "q_index": 0,
    "answers": [],
    "phase": "welcome",   # welcome | quiz | result
    "prediction": None,
    "probabilities": None,
    "chat_qa": [],
}
for _k, _v in STATE_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v.copy() if isinstance(_v, (list, dict)) else _v


def reset_app():
    for k, v in STATE_DEFAULTS.items():
        st.session_state[k] = v.copy() if isinstance(v, (list, dict)) else v


def predict_prakriti(answers):
    X = np.array(answers).reshape(1, -1)
    proba = MODEL.predict_proba(X)[0]
    return PRAKRITI_LABELS[int(np.argmax(proba))], proba


def bubble(role, text):
    st.markdown(f'<div class="bubble {role}">{html.escape(text)}</div>', unsafe_allow_html=True)


def card(title, items, kind=""):
    rows = "".join(f'<div class="item">{html.escape(i)}</div>' for i in items)
    st.markdown(f'<div class="card {kind}"><h4>{title}</h4>{rows}</div>', unsafe_allow_html=True)


# ─── Simple rule-based chatbot ────────────────────────────────────────────────
def chatbot_respond(question, prakriti, info, diet):
    q = question.lower()

    if any(w in q for w in ["what is", "explain", "tell me", "about", "meaning", "prakriti"]):
        return (
            f"**{prakriti} Prakriti** is governed by the {info['element']} elements. 🌿\n\n"
            f"{info['description']}\n\n"
            f"**Key traits:** {info['traits']}"
        )
    elif any(w in q for w in ["eat", "food", "diet", "meal", "nutrition"]):
        favour_str = "\n".join(diet["favor"][:5])
        return (
            f"For **{prakriti}** types, the key principle is: *{diet['principle']}*\n\n"
            f"**Top foods to favour:**\n{favour_str}\n\n"
            f"Would you like tips on what to avoid or meal timing?"
        )
    elif any(w in q for w in ["avoid", "don't", "bad", "harmful", "wrong"]):
        avoid_str = "\n".join(diet["avoid"])
        return (
            f"**{prakriti}** types should try to avoid:\n\n{avoid_str}\n\n"
            f"These can aggravate your dosha and lead to imbalance. 🙏"
        )
    elif any(w in q for w in ["tip", "advice", "suggestion", "meal", "time", "when"]):
        tips_str = "\n".join(diet["meal_tips"])
        return f"**Meal tips for {prakriti}:**\n\n{tips_str}"
    elif any(w in q for w in ["herb", "supplement", "plant", "medicine"]):
        return (
            f"Recommended herbs for **{prakriti}** Prakriti:\n\n"
            f"🌿 **{diet['herbs']}**\n\n"
            f"These herbs help balance your dominant dosha. Always consult an Ayurvedic practitioner before starting any supplement."
        )
    elif any(w in q for w in ["vata", "pitta", "kapha", "dosha", "three"]):
        return (
            "The three Doshas in Ayurveda are:\n\n"
            "🌬️ Vata — Air & Space — governs movement and communication \n\n"
            "🔥 Pitta — Fire & Water — governs transformation and metabolism\n\n"
            "🌊 Kapha— Earth & Water — governs structure and lubrication\n\n"
            f"Your dominant dosha is **{prakriti}** {info['emoji']}"
        )
    elif any(w in q for w in ["balance", "imbalance", "fix", "heal", "help"]):
        return (
            f"To keep your **{prakriti}** dosha in balance:\n\n"
            f"• Follow the diet recommendations above\n"
            f"• Maintain regular daily routines (*Dinacharya*)\n"
            f"• Get adequate sleep and avoid stress\n"
            f"• Use the herbs: {diet['herbs']}\n"
            f"• Consider consulting an Ayurvedic practitioner for a personalised plan 🙏"
        )
    elif any(w in q for w in ["exercise", "workout", "yoga", "activity"]):
        ex = {
            "Vata": "Gentle, grounding exercises — yoga, walking, tai chi, swimming. Avoid exhausting high-intensity workouts.",
            "Pitta": "Moderate, cooling exercises — swimming, cycling, hiking in cool weather. Avoid overheating and excessive competition.",
            "Kapha": "Vigorous, stimulating exercises — running, aerobics, weight training, HIIT. Kapha benefits most from intense activity!",
        }
        return f"Exercise for {prakriti} Prakriti:\n\n🏃 {ex[prakriti]}"
    elif any(w in q for w in ["sleep", "rest", "bedtime", "wake"]):
        sl = {
            "Vata": "Aim for 7–8 hours. Go to bed by 10 PM. Create a calming bedtime routine — warm milk, light reading.",
            "Pitta": "Aim for 7–8 hours. Avoid working late. Cool the bedroom and avoid stimulating content before bed.",
            "Kapha": "Limit to 7–8 hours maximum. Avoid oversleeping — it increases Kapha. Wake up by 6 AM ideally.",
        }
        return f"Sleep tips for {prakriti}:\n\n😴 {sl[prakriti]}"
    else:
        return (
            f"Great question! As a **{prakriti}** type, everything in Ayurveda is personalised to your constitution.\n\n"
            f"You can ask me about:\n"
            f"• 🥗 Diet and foods to eat or avoid\n"
            f"• 🌿 Herbs and supplements\n"
            f"• 🏃 Best exercises for your type\n"
            f"• 😴 Sleep recommendations\n"
            f"• ⚖️ Balancing your dosha\n\n"
            f"What would you like to know? 🙏"
        )


# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="hero">
    <div class="logo">🌿</div>
    <h1>{APP_NAME}</h1>
    <p>{APP_TAGLINE}</p>
</div>
""", unsafe_allow_html=True)

# ─── Welcome ──────────────────────────────────────────────────────────────────
if st.session_state.phase == "welcome":
    st.markdown("""
    <div class="card">
        <h4>Namaste 🙏</h4>
        <p style="margin:0 0 10px">In Ayurveda, <b>Prakriti</b> is your natural mind-body constitution, a blend of three
        <b>Doshas</b>: 🌬️ Vata (air &amp; space), 🔥 Pitta (fire &amp; water) and 🌊 Kapha (earth &amp; water).</p>
        <p style="margin:0">Answer 15 short questions based on your <i>natural tendencies</i>, not how you feel today.
        A Random Forest model will predict your Prakriti and suggest a personalised diet.</p>
    </div>
    """, unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if st.button("Start the quiz", type="primary", use_container_width=True):
            st.session_state.phase = "quiz"
            st.rerun()

# ─── Quiz ─────────────────────────────────────────────────────────────────────
elif st.session_state.phase == "quiz":
    q_idx, total = st.session_state.q_index, len(QUESTIONS)
    q = QUESTIONS[q_idx]

    st.progress(q_idx / total)
    st.markdown(f'<div class="progress-text">Question {q_idx + 1} of {total}</div>', unsafe_allow_html=True)

    for msg in st.session_state.history[-4:]:   # show only the last couple of exchanges
        bubble(msg["role"], msg["text"])
    bubble("bot", q["text"])

    for i, option in enumerate(q["options"]):
        if st.button(option, key=f"opt_{q_idx}_{i}", use_container_width=True):
            st.session_state.history += [{"role": "bot", "text": q["text"]}, {"role": "user", "text": option}]
            st.session_state.answers.append(i)
            st.session_state.q_index += 1
            if st.session_state.q_index >= total:
                pred, proba = predict_prakriti(st.session_state.answers)
                st.session_state.prediction, st.session_state.probabilities = pred, proba
                st.session_state.phase = "result"
            st.rerun()

# ─── Result ───────────────────────────────────────────────────────────────────
elif st.session_state.phase == "result":
    prakriti = st.session_state.prediction
    proba = st.session_state.probabilities
    info, diet = PRAKRITI_INFO[prakriti], DIET_SUGGESTIONS[prakriti]
    color = info["color"]

    st.markdown(f"""
    <div class="result" style="background: linear-gradient(160deg, {color}14, {color}2e);">
        <div class="emoji">{info['emoji']}</div>
        <div class="label">Your dominant dosha</div>
        <h2 style="color:{color}">{prakriti}</h2>
        <div class="sub">{info['element']}</div>
        <div class="desc">{info['description']}</div>
    </div>
    """, unsafe_allow_html=True)

    bars = "".join(
        f'<div class="bar-row"><span class="name">{lbl}</span>'
        f'<div class="track"><div class="fill" style="width:{p*100:.0f}%; background:{PRAKRITI_INFO[lbl]["color"]}"></div></div>'
        f'<span class="pct">{p*100:.0f}%</span></div>'
        for lbl, p in zip(PRAKRITI_LABELS, proba)
    )
    st.markdown(f'<div class="card"><h4>Dosha breakdown</h4>{bars}</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card"><h4>Traits &amp; qualities</h4>
        <div class="item"><b>Traits:</b> {info['traits']}</div>
        <div class="item"><b>Qualities:</b> {info['qualities']}</div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"## Diet for {prakriti}")
    st.markdown(f'<div class="card"><h4>Core principle</h4>{diet["principle"]}</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        card("Favour", diet["favor"], "good")
    with col_b:
        card("Avoid", diet["avoid"], "bad")
    card("Meal tips", diet["meal_tips"])
    st.markdown(f'<div class="card"><h4>Herbs &amp; supplements</h4>🌱 {diet["herbs"]}</div>', unsafe_allow_html=True)

    # ── Follow-up chat ────────────────────────────────────────────────────────
    st.markdown("## Ask about your Prakriti")
    with st.chat_message("assistant", avatar="🌿"):
        st.markdown(
            f"You're **{prakriti}** {info['emoji']}. Ask me about diet, herbs, exercise, sleep, or balancing your dosha."
        )
    for m in st.session_state.chat_qa:
        with st.chat_message("user" if m["role"] == "user" else "assistant",
                             avatar=None if m["role"] == "user" else "🌿"):
            st.markdown(m["text"])

    if user_q := st.chat_input("Ask about diet, herbs, exercise, sleep…"):
        st.session_state.chat_qa.append({"role": "user", "text": user_q})
        st.session_state.chat_qa.append({"role": "bot", "text": chatbot_respond(user_q, prakriti, info, diet)})
        st.rerun()

    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        if st.button("Retake the quiz", use_container_width=True):
            reset_app()
            st.rerun()

st.markdown(
    '<div class="disclaimer">DoshaSense is an educational project and not a substitute for professional medical advice.<br>'
    'Consult a qualified Ayurvedic practitioner before making health decisions.</div>',
    unsafe_allow_html=True,
)
