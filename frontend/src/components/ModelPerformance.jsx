import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

export default function ModelPerformance({ data = [] }) {
  return (
    <div className="panel">
      <h2 className="text-lg font-semibold">
        ML Model Performance Comparison
      </h2>

      <p className="text-sm text-slate-500 mt-2 mb-6">
        Historical chronological test dataset
      </p>

      <div className="h-96">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data}>
            <CartesianGrid
              stroke="#263244"
              strokeDasharray="3 3"
            />

            <XAxis dataKey="model" stroke="#94a3b8" />

            <YAxis domain={[0, 1]} stroke="#94a3b8" />

            <Tooltip
              contentStyle={{
                background: "#111827",
                border: "1px solid #334155",
              }}
            />

            <Legend />

            <Bar
              dataKey="balanced_accuracy"
              name="Balanced Accuracy"
              fill="#22d3ee"
            />

            <Bar
              dataKey="recall"
              name="Recall"
              fill="#818cf8"
            />

            <Bar
              dataKey="f1_score"
              name="F1 Score"
              fill="#34d399"
            />

            <Bar
              dataKey="average_precision"
              name="Average Precision"
              fill="#f59e0b"
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="overflow-x-auto mt-6">
        <table className="w-full text-sm text-left">
          <thead className="bg-slate-900 text-slate-400">
            <tr>
              {[
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "AP",
              ].map((name) => (
                <th key={name} className="p-3">
                  {name}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {data.map((row) => (
              <tr
                key={row.model}
                className="border-b border-slate-800"
              >
                <td className="p-3">{row.model}</td>

                {[
                  "accuracy",
                  "precision",
                  "recall",
                  "f1_score",
                  "roc_auc",
                  "average_precision",
                ].map((key) => (
                  <td key={key} className="p-3">
                    {row[key] == null
                      ? "—"
                      : Number(row[key]).toFixed(4)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="text-xs text-amber-400 mt-5">
        Limited positive flood events and assumed non-event
        labels. Metrics are experimental and do not establish
        operational forecasting reliability.
      </p>
    </div>
  );
}