import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

const COLORS = {
  "Very Low": "#15803d",
  Low: "#84cc16",
  Moderate: "#eab308",
  High: "#f97316",
  "Very High": "#dc2626",
  Unknown: "#9ca3af",
};

export default function HazardDistribution({ summary }) {
  const data = Object.entries(
    summary?.hazard_distribution || {}
  ).map(([name, value]) => ({
    name,
    value,
  }));

  return (
    <div className="panel">
      <h2 className="text-lg font-semibold">
        Spatial Hazard Distribution
      </h2>

      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              innerRadius={65}
              outerRadius={95}
              paddingAngle={2}
            >
              {data.map((entry) => (
                <Cell
                  key={entry.name}
                  fill={COLORS[entry.name] || "#9ca3af"}
                />
              ))}
            </Pie>

            <Tooltip
              contentStyle={{
                background: "#111827",
                border: "1px solid #334155",
                borderRadius: 8,
              }}
            />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <div className="space-y-3">
        {data.map(({ name, value }) => (
          <div
            key={name}
            className="flex items-center justify-between"
          >
            <div className="flex items-center gap-2">
              <span
                className="w-3 h-3 rounded-sm"
                style={{ backgroundColor: COLORS[name] }}
              />

              <span className="text-sm text-slate-400">
                {name}
              </span>
            </div>

            <span className="font-semibold">
              {value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}