
import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime, date, timezone, timedelta
try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Europe/Vienna")
except Exception:
    TZ = timezone(timedelta(hours=1))

def local_now():
    return datetime.now(TZ)
import calendar
import psycopg2

DB = "house_records.db"

st.set_page_config(
    page_title="Roommate House Manager",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- DATABASE ----------
# If Supabase details exist in the secrets, use Supabase (online).
# Otherwise use the local file house_records.db.
try:
    PG = dict(st.secrets["database"])
except Exception:
    PG = None

class PGConn:
    def __init__(self):
        self.con = psycopg2.connect(
            host=PG["host"], port=int(PG["port"]), dbname=PG["dbname"],
            user=PG["user"], password=PG["password"], sslmode="require"
        )
    def __enter__(self):
        return self
    def __exit__(self, et, ev, tb):
        if et:
            self.con.rollback()
        else:
            self.con.commit()
        self.con.close()
    def execute(self, sql, params=()):
        cur = self.con.cursor()
        cur.execute(sql.replace("?", "%s"), params)
        return cur

def connect():
    if PG:
        return PGConn()
    return sqlite3.connect(DB, check_same_thread=False)

def setup():
    if PG:
        return  # tables already created in Supabase
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT,
                person TEXT,
                details TEXT,
                date TEXT,
                time TEXT,
                month TEXT
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS roommates (
                name TEXT PRIMARY KEY,
                active INTEGER DEFAULT 1
            )
        """)

        # Keep compatibility with an existing database
        columns = [r[1] for r in con.execute(
            "PRAGMA table_info(records)"
        ).fetchall()]
        for col in ["task", "person", "details", "date", "time", "month"]:
            if col not in columns:
                con.execute(f"ALTER TABLE records ADD COLUMN {col} TEXT")

        people_columns = [r[1] for r in con.execute(
            "PRAGMA table_info(roommates)"
        ).fetchall()]
        if "active" not in people_columns:
            con.execute(
                "ALTER TABLE roommates ADD COLUMN active INTEGER DEFAULT 1"
            )

        for name in ["Nabeel", "Shive G", "Sameer", "Rohit Kumar"]:
            con.execute(
                "INSERT OR IGNORE INTO roommates (name, active) VALUES (?, 1)",
                (name,)
            )

def get_people(active=True):
    with connect() as con:
        if active:
            rows = con.execute(
                "SELECT name FROM roommates WHERE active=1 ORDER BY name"
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT name FROM roommates WHERE active=0 ORDER BY name"
            ).fetchall()
    return [r[0] for r in rows]

def get_records():
    with connect() as con:
        cur = con.execute(
            "SELECT * FROM records ORDER BY date DESC, time DESC"
        )
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)

def save_record(task, person, details):
    now = local_now()
    with connect() as con:
        con.execute("""
            INSERT INTO records (task, person, details, date, time, month)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            task, person, details,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M"),
            now.strftime("%Y-%m")
        ))

setup()
df = get_records()
people = get_people()

# ---------- DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: #f3f5fa;
    color: #111d35;
}
section[data-testid="stSidebar"] {
    background: #0e1c36;
}
section[data-testid="stSidebar"] * {
    color: #f5f7ff !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 10px;
    padding: 9px 12px;
}
h1, h2, h3 {
    color: #101c34;
    font-weight: 750;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e3e7ef;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 2px 8px rgba(20,35,60,.04);
}
div[data-testid="stForm"] {
    background: white;
    border: 1px solid #e1e5ed;
    border-radius: 14px;
    padding: 20px;
}
div.stButton > button, div.stFormSubmitButton > button {
    background: #1768d5;
    color: white;
    border: 0;
    border-radius: 9px;
    padding: 8px 18px;
    font-weight: 650;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    background: #0e50ad;
    color: white;
}
div[data-testid="stDataFrame"] {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🏠 Roommate")
    st.markdown("### House Manager")
    st.caption("YOUR SHARED HOME")
    st.divider()

    page = st.radio(
        "MENU",
        [
            "🏠 Overview",
            "🍳 Cooking",
            "🧹 Cleaning",
            "🗑️ Bins",
            "🕒 History",
            "📊 Monthly Summary",
            "⚙️ Settings"
        ],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Roommate House Manager")

# ---------- HELPERS ----------
def records_for_month(data, month):
    if data.empty:
        return data
    return data[data["month"] == month].copy()

def show_table(data):
    if data.empty:
        st.info("No records yet.")
        return
    view = data[["date", "time", "person", "task", "details"]].copy()
    view.columns = ["Date", "Time", "Roommate", "Task", "Details"]
    st.dataframe(view, use_container_width=True, hide_index=True)

def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)

def record_form(task, details_label, choices):
    if not people:
        st.warning("Please add a roommate in Settings first.")
        return
    with st.form("record_" + task):
        person = st.selectbox("Who completed this task?", people)
        detail = st.selectbox(details_label, choices)
        submitted = st.form_submit_button("Save Record")
        if submitted:
            save_record(task, person, detail)
            st.success("Record saved with today's date and current time.")
            st.rerun()

# ---------- OVERVIEW ----------
if page == "🏠 Overview":
    heading("🏠 House Dashboard", "Your shared home · Monthly overview")

    today_month = local_now().date().strftime("%Y-%m")
    month_df = records_for_month(df, today_month)

    cooking = len(month_df[month_df["task"] == "Cooking"]) if not month_df.empty else 0
    cleaning = len(month_df[month_df["task"] == "Cleaning"]) if not month_df.empty else 0
    bio = len(month_df[
        (month_df["task"] == "Bins") & (month_df["details"] == "Bio Bin")
    ]) if not month_df.empty else 0
    mull = len(month_df[
        (month_df["task"] == "Bins") & (month_df["details"] == "Müll Bin")
    ]) if not month_df.empty else 0

    a, b, c, d = st.columns(4)
    with a:
        st.metric("🍳 Cooking", cooking, "tasks this month")
    with b:
        st.metric("🧹 Cleaning", cleaning, "tasks this month")
    with c:
        st.metric("🌿 Bio Bin", bio, "times emptied")
    with d:
        st.metric("🗑️ Müll Bin", mull, "times emptied")

    left, right = st.columns(2)

    with left:
        st.subheader("Task Completion by Roommate")
        if not month_df.empty:
            counts = month_df.groupby("person").size()
            for person in people:
             st.markdown(f"**{person}**")
             st.markdown(f"**{int(counts.get(person, 0))} tasks completed**")
        else:
            st.info("No tasks recorded this month.")

    with right:
        st.subheader("Recent Activities")
        if not df.empty:
            for _, r in df.head(6).iterrows():
                st.markdown(
                    f"**{r['person']}** · {r['details']}  \n"
                    f"<small>{r['date']} · {r['time']}</small>",
                    unsafe_allow_html=True
                )
                st.divider()
        else:
            st.info("No activities recorded yet.")

    st.subheader("Cleaning Summary · By Date")
    cleaning_df = df[df["task"] == "Cleaning"] if not df.empty else df
    show_table(cleaning_df)

    st.subheader("Cooking Summary")
    cooking_df = df[df["task"] == "Cooking"] if not df.empty else df
    show_table(cooking_df)

# ---------- COOKING ----------
elif page == "🍳 Cooking":
    heading("🍳 Cooking", "Record who prepared lunch or dinner.")
    record_form("Cooking", "Meal", ["Lunch", "Dinner"])
    st.divider()
    st.subheader("Cooking History · By Date")
    show_table(df[df["task"] == "Cooking"] if not df.empty else df)

# ---------- CLEANING ----------
elif page == "🧹 Cleaning":
    heading("🧹 Cleaning", "Record every cleaning activity with its date and method.")
    with st.form("cleaning_form"):
        if people:
            person = st.selectbox("Who cleaned?", people)
            area = st.selectbox(
                "Area",
                ["Room 1", "Room 2", "Kitchen", "Toilet"]
            )
            method = st.selectbox("Method", ["Mopped", "Vacuumed"])
            submitted = st.form_submit_button("Save Cleaning Record")
            if submitted:
                save_record("Cleaning", person, f"{area} - {method}")
                st.success("Cleaning record saved with date and time.")
                st.rerun()
        else:
            st.warning("Add a roommate in Settings first.")

    st.divider()
    st.subheader("Cleaning History · By Date")
    cleaning_df = df[df["task"] == "Cleaning"] if not df.empty else df
    show_table(cleaning_df)

# ---------- BINS ----------
elif page == "🗑️ Bins":
    heading("🗑️ Bins", "Record whenever a bin is emptied.")
    record_form("Bins", "Which bin was emptied?", ["Bio Bin", "Müll Bin"])
    st.divider()
    st.subheader("Bin History · By Date")
    bins_df = df[df["task"] == "Bins"] if not df.empty else df
    show_table(bins_df)

# ---------- HISTORY ----------
elif page == "🕒 History":
    heading("🕒 Task History", "See all activities and remove incorrect entries.")
    if not df.empty:
        search = st.text_input("Search by roommate, task or details")
        filtered = df.copy()
        if search:
            mask = (
                filtered["person"].str.contains(search, case=False, na=False)
                | filtered["task"].str.contains(search, case=False, na=False)
                | filtered["details"].str.contains(search, case=False, na=False)
            )
            filtered = filtered[mask]
        show_table(filtered)

        st.divider()
        st.subheader("Delete an incorrect record")
        choices = {
            f"#{int(r['id'])} · {r['date']} · {r['person']} · {r['details']}": int(r["id"])
            for _, r in filtered.iterrows()
        }
        if choices:
            selected = st.selectbox("Select the record to delete", list(choices.keys()))
            confirm = st.checkbox("I confirm I want to delete this record.")
            if st.button("Delete Selected Record", disabled=not confirm):
                with connect() as con:
                    con.execute("DELETE FROM records WHERE id=?", (choices[selected],))
                st.success("Record deleted.")
                st.rerun()
    else:
        st.info("No records yet.")

# ---------- MONTHLY SUMMARY ----------
elif page == "📊 Monthly Summary":
    heading("📊 Monthly Summary", "Review task totals for a selected month.")
    months = sorted(
        df["month"].dropna().unique().tolist(), reverse=True
    ) if not df.empty else []
    current = local_now().date().strftime("%Y-%m")
    if current not in months:
        months.insert(0, current)

    selected_month = st.selectbox("Choose month", months)
    data = records_for_month(df, selected_month)

    st.subheader(calendar.month_name[int(selected_month[5:7])] + " " + selected_month[:4])
    x, y, z, w = st.columns(4)
    x.metric("🍳 Cooking", int((data["task"] == "Cooking").sum()))
    y.metric("🧹 Cleaning", int((data["task"] == "Cleaning").sum()))
    z.metric("🌿 Bio Bin", int((data["details"] == "Bio Bin").sum()))
    w.metric("🗑️ Müll Bin", int((data["details"] == "Müll Bin").sum()))

    st.subheader("Tasks by Roommate")
    if not data.empty:
        counts = data.groupby("person").size().reset_index(name="Tasks")
        counts.columns = ["Roommate", "Tasks"]
        st.dataframe(counts, use_container_width=True, hide_index=True)
    else:
        st.info("No records for this month.")

    st.subheader("All Records for This Month")
    show_table(data)

# ---------- SETTINGS ----------
elif page == "⚙️ Settings":
    heading("⚙️ Settings", "Manage the people living in your house.")

    st.subheader("➕ Add a Roommate")
    with st.form("add_roommate"):
        new_name = st.text_input("Roommate name")
        add = st.form_submit_button("Add Roommate")
        if add:
            name = new_name.strip()
            if not name:
                st.error("Please enter a name.")
            elif name.lower() in [p.lower() for p in get_people(False) + get_people(True)]:
                st.error("This name already exists.")
            else:
                with connect() as con:
                    con.execute(
                        "INSERT INTO roommates (name, active) VALUES (?, 1)",
                        (name,)
                    )
                st.success(f"{name} added.")
                st.rerun()

    st.divider()
    st.subheader("👥 Active Roommates")
    active_people = get_people()
    if active_people:
        for person in active_people:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**👤 {person}**")
            if col2.button("Remove", key="remove_" + person):
                st.session_state["remove_person"] = person

        if st.session_state.get("remove_person"):
            person = st.session_state["remove_person"]
            st.warning(
                f"Remove {person} from the active list? "
                "Their old task records will be kept."
            )
            yes, no = st.columns(2)
            if yes.button("Confirm removal"):
                with connect() as con:
                    con.execute(
                        "UPDATE roommates SET active=0 WHERE name=?",
                        (person,)
                    )
                del st.session_state["remove_person"]
                st.rerun()
            if no.button("Cancel"):
                del st.session_state["remove_person"]
                st.rerun()
    else:
        st.info("No active roommates. Add someone above.")

    st.divider()
    st.subheader("📜 Previous Roommates")
    previous = get_people(False)
    if previous:
        for person in previous:
            st.write("• " + person)
    else:
        st.caption("No previous roommates.")

    st.divider()
    st.caption("Roommate House Manager · Shared home, organised.")
