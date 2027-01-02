import { useEffect, useState } from "react";
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, ResponsiveContainer } from "recharts";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const EMPTY = { start: "", end: "", season: "", weather: "", workingday: "" };

const css = `
.wrap{max-width:1100px;margin:0 auto;padding:16px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
nav button{padding:8px 14px;border:1px solid #ccd;border-radius:8px;background:#fff;cursor:pointer}
nav button.on{background:#2563eb;color:#fff;border-color:#2563eb}
.cards{display:flex;gap:14px;flex-wrap:wrap}
.card{background:#fff;border:1px solid #e3e5ea;border-radius:10px;padding:16px;min-width:180px}
.card small{color:#666}.card b{display:block;font-size:24px;margin-top:4px}
.filters{display:flex;gap:12px;flex-wrap:wrap;background:#fff;padding:12px;border-radius:10px;margin-bottom:14px}
.filters label{display:flex;flex-direction:column;font-size:13px;gap:4px}
.box{background:#fff;border:1px solid #e3e5ea;border-radius:10px;padding:14px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:6px 8px;border-bottom:1px solid #eee;text-align:left}
th{cursor:pointer;background:#fafafa}
.heat td{text-align:center;padding:4px;font-size:11px;border:1px solid #fff}
.chat{max-height:380px;overflow:auto;margin-bottom:10px}
.msg{padding:10px;border-radius:8px;margin:6px 0;white-space:pre-wrap}
.u{background:#e8f0fe}.a{background:#f1f3f4}
.src{font-size:12px;color:#555;margin-top:6px}
input,select,button{font:inherit}
.err{color:#b00020}
`;

const qs = (p) => {
  const s = new URLSearchParams();
  Object.entries(p).forEach(([k, v]) => { if (v !== "" && v != null) s.append(k, v); });
  return s.toString();
};

function useGet(path, params = {}) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const key = `${path}?${qs(params)}`;
  useEffect(() => {
    let alive = true;
    setData(null); setError("");
    fetch(`${API}${key}`)
      .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then((d) => alive && setData(d))
      .catch(() => alive && setError("Could not load data from the API"));
    return () => { alive = false; };
  }, [key]);
  return { data, error };
}

function Filters({ f, onChange }) {
  const set = (k) => (e) => onChange({ ...f, [k]: e.target.value });
  return (
    <div className="filters">
      <label>From<input type="date" value={f.start} onChange={set("start")} /></label>
      <label>To<input type="date" value={f.end} onChange={set("end")} /></label>
      <label>Season
        <select value={f.season} onChange={set("season")}>
          <option value="">All</option><option value="1">Spring</option>
          <option value="2">Summer</option><option value="3">Fall</option><option value="4">Winter</option>
        </select></label>
      <label>Weather
        <select value={f.weather} onChange={set("weather")}>
          <option value="">All</option><option value="1">Clear</option>
          <option value="2">Mist / cloudy</option><option value="3">Light rain / snow</option>
          <option value="4">Heavy rain</option>
        </select></label>
      <label>Day type
        <select value={f.workingday} onChange={set("workingday")}>
          <option value="">All</option><option value="1">Working day</option><option value="0">Weekend / holiday</option>
        </select></label>
      <button onClick={() => onChange(EMPTY)}>Reset</button>
    </div>
  );
}

function Status({ r }) {
  if (r.error) return <p className="err">{r.error}</p>;
  if (!r.data) return <p>Loading...</p>;
  return null;
}

function Overview() {
  const r = useGet("/summary");
  if (r.error || !r.data) return <Status r={r} />;
  const s = r.data;
  const cards = [
    ["Total rentals", s.total_rentals.toLocaleString()],
    ["Avg rentals / hour", s.avg_per_hour],
    ["Peak hour", `${s.peak_hour}:00`],
    ["Date coverage", `${s.date_start} to ${s.date_end}`],
  ];
  return (
    <>
      <div className="cards">
        {cards.map(([l, v]) => <div className="card" key={l}><small>{l}</small><b>{v}</b></div>)}
      </div>
      <div className="box" style={{ marginTop: 16 }}>
        <b>About this dashboard</b>
        <p>Hourly bike-rental demand (2011-2012). Use Explore and Charts to filter the data, Predict for a model estimate, and the Assistant for questions about the project.</p>
      </div>
    </>
  );
}

const COLS = ["datetime", "season", "weather", "temp", "humidity", "windspeed", "workingday", "count"];

function Explore() {
  const [f, setF] = useState(EMPTY);
  const [offset, setOffset] = useState(0);
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState({ col: "datetime", dir: 1 });
  const r = useGet("/data", { ...f, limit: 50, offset });
  let rows = r.data?.rows || [];
  if (search) rows = rows.filter((x) => COLS.some((c) => String(x[c]).toLowerCase().includes(search.toLowerCase())));
  rows = [...rows].sort((a, b) => (a[sort.col] > b[sort.col] ? 1 : -1) * sort.dir);
  const total = r.data?.total || 0;
  return (
    <>
      <Filters f={f} onChange={(nf) => { setF(nf); setOffset(0); }} />
      <div className="box">
        <input placeholder="Search this page..." value={search} onChange={(e) => setSearch(e.target.value)} />
        <Status r={r} />
        {r.data && (
          <>
            <p>{total.toLocaleString()} records match. Showing {offset + 1}-{Math.min(offset + 50, total)}.</p>
            <div style={{ overflowX: "auto" }}>
              <table>
                <thead><tr>{COLS.map((c) => (
                  <th key={c} onClick={() => setSort({ col: c, dir: sort.col === c ? -sort.dir : 1 })}>{c}</th>
                ))}</tr></thead>
                <tbody>{rows.map((x, i) => <tr key={i}>{COLS.map((c) => <td key={c}>{x[c]}</td>)}</tr>)}</tbody>
              </table>
            </div>
            <button disabled={offset === 0} onClick={() => setOffset(offset - 50)}>Previous</button>{" "}
            <button disabled={offset + 50 >= total} onClick={() => setOffset(offset + 50)}>Next</button>
          </>
        )}
      </div>
    </>
  );
}

function Heatmap({ data }) {
  const map = {};
  let max = 1;
  data.forEach((d) => { map[`${d.hour}-${d.weekday}`] = d.avg_rentals; max = Math.max(max, d.avg_rentals); });
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="heat">
        <thead><tr><th>Hour</th>{DAYS.map((d) => <th key={d}>{d}</th>)}</tr></thead>
        <tbody>
          {Array.from({ length: 24 }, (_, h) => (
            <tr key={h}><th>{h}:00</th>
              {DAYS.map((_, w) => {
                const v = map[`${h}-${w}`];
                return <td key={w} style={{ background: v == null ? "#eee" : `rgba(37,99,235,${0.08 + 0.92 * (v / max)})`, color: v / max > 0.55 ? "#fff" : "#111" }}>{v == null ? "" : Math.round(v)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Charts() {
  const [f, setF] = useState(EMPTY);
  const hourly = useGet("/charts/hourly", f);
  const monthly = useGet("/charts/monthly", f);
  const heat = useGet("/charts/heatmap", f);
  return (
    <>
      <Filters f={f} onChange={setF} />
      <div className="box"><b>Average rentals by hour</b>
        <Status r={hourly} />
        {hourly.data && <ResponsiveContainer width="100%" height={280}><LineChart data={hourly.data}>
          <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="hour" /><YAxis /><Tooltip />
          <Line type="monotone" dataKey="avg_rentals" stroke="#2563eb" strokeWidth={2} dot={false} />
        </LineChart></ResponsiveContainer>}
      </div>
      <div className="box"><b>Average rentals by month</b>
        <Status r={monthly} />
        {monthly.data && <ResponsiveContainer width="100%" height={280}><BarChart data={monthly.data}>
          <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="month" /><YAxis /><Tooltip />
          <Bar dataKey="avg_rentals" fill="#16a34a" />
        </BarChart></ResponsiveContainer>}
      </div>
      <div className="box"><b>Demand heatmap (hour x weekday)</b>
        <Status r={heat} />
        {heat.data && <Heatmap data={heat.data} />}
      </div>
    </>
  );
}

function Predict() {
  const [form, setForm] = useState({ when: "2012-08-07T17:00", temp: 28, humidity: 50, windspeed: 10, weather: 1, holiday: 0 });
  const [res, setRes] = useState(null);
  const [err, setErr] = useState("");
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const submit = async () => {
    setErr(""); setRes(null);
    try {
      const r = await fetch(`${API}/predict`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...form, when: form.when + ":00", temp: +form.temp, humidity: +form.humidity, windspeed: +form.windspeed, weather: +form.weather, holiday: +form.holiday }),
      });
      if (!r.ok) throw new Error();
      setRes(await r.json());
    } catch { setErr("Prediction failed. Check the inputs and that the API is running."); }
  };
  return (
    <div className="box">
      <div className="filters">
        <label>Date and time<input type="datetime-local" value={form.when} onChange={set("when")} /></label>
        <label>Temp (C)<input type="number" value={form.temp} onChange={set("temp")} /></label>
        <label>Humidity (%)<input type="number" value={form.humidity} onChange={set("humidity")} /></label>
        <label>Wind speed<input type="number" value={form.windspeed} onChange={set("windspeed")} /></label>
        <label>Weather
          <select value={form.weather} onChange={set("weather")}>
            <option value="1">Clear</option><option value="2">Mist / cloudy</option><option value="3">Light rain / snow</option>
          </select></label>
        <label>Holiday
          <select value={form.holiday} onChange={set("holiday")}><option value="0">No</option><option value="1">Yes</option></select></label>
        <button onClick={submit}>Predict</button>
      </div>
      {err && <p className="err">{err}</p>}
      {res && <div className="card"><small>Estimated rentals that hour</small><b>{res.predicted_rentals}</b></div>}
      <p style={{ color: "#555" }}>Model estimate (Gradient Boosting) trained on 2011-2012 data. It is not a live forecast, and the year is fixed to 2012.</p>
    </div>
  );
}

function Assistant() {
  const [msgs, setMsgs] = useState([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const send = async () => {
    const question = q.trim();
    if (question.length < 3 || busy) return;
    setMsgs((m) => [...m, { role: "u", text: question }]);
    setQ(""); setBusy(true);
    try {
      const r = await fetch(`${API}/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || "error");
      setMsgs((m) => [...m, { role: "a", text: d.answer, sources: d.sources, route: d.route }]);
    } catch (e) {
      setMsgs((m) => [...m, { role: "a", text: `The assistant is unavailable: ${e.message}` }]);
    }
    setBusy(false);
  };
  return (
    <div className="box">
      <div className="chat">
        {msgs.length === 0 && <p>Ask about the data, the model or the findings. Exact dataset numbers are calculated from the data, not guessed.</p>}
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>{m.text}
            {m.sources && <div className="src">{m.route === "analytics" ? "Calculated from the dataset" : "Sources"}: {m.sources.map((s) => `${s.source} | ${s.section}`).join("; ")}</div>}
          </div>
        ))}
        {busy && <p>Thinking...</p>}
      </div>
      <input style={{ width: "75%" }} value={q} placeholder="Ask a question..." onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && send()} />{" "}
      <button onClick={send} disabled={busy}>Send</button>
    </div>
  );
}

function About() {
  return (
    <div className="box">
      <b>Methodology</b>
      <ul>
        <li>Data: Kaggle Bike Sharing Demand (train.csv), cleaned in notebook 01.</li>
        <li>Model: Gradient Boosting on log1p(count), chronological 80/20 split. Linear Regression and a mean baseline are compared in notebook 03.</li>
        <li>Assistant: retrieval (ChromaDB) over project documents plus live pandas calculations for exact numbers.</li>
        <li>Limitations: 2011-2012 data only, days 1-19 of each month, not a live forecast.</li>
      </ul>
    </div>
  );
}

const TABS = { Overview, Explore, Charts, Predict, Assistant, About };

export default function App() {
  const [tab, setTab] = useState("Overview");
  const Page = TABS[tab];
  return (
    <div className="wrap">
      <style>{css}</style>
      <h1>CampusCycle</h1>
      <nav>{Object.keys(TABS).map((t) => (
        <button key={t} className={t === tab ? "on" : ""} onClick={() => setTab(t)}>{t}</button>
      ))}</nav>
      <Page />
    </div>
  );
}