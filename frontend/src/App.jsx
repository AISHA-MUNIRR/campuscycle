import { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";

export default function App() {
  const [s, setS] = useState(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    fetch(`${API}/summary`)
      .then((r) => r.json())
      .then(setS)
      .catch(() => setErr("Could not reach the API"));
  }, []);

  if (err) return <p>{err}</p>;
  if (!s) return <p>Loading...</p>;

  const cards = [
    ["Total rentals", s.total_rentals.toLocaleString()],
    ["Avg rentals / hour", s.avg_per_hour],
    ["Peak hour", `${s.peak_hour}:00`],
    ["Date coverage", `${s.date_start} to ${s.date_end}`],
  ];

  return (
    <div style={{ padding: 24, fontFamily: "sans-serif" }}>
      <h1>CampusCycle</h1>
      <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
        {cards.map(([label, value]) => (
          <div key={label} style={{ border: "1px solid #ddd", borderRadius: 8, padding: 16, minWidth: 180 }}>
            <div style={{ color: "#666", fontSize: 14 }}>{label}</div>
            <div style={{ fontSize: 24, fontWeight: 600 }}>{value}</div>
          </div>
        ))}
      </div>
    </div>
  );
}