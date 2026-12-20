export default function StatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  color = "#22d3ee",
}) {
  return (
    <div className="panel">
      <div className="flex justify-between items-center">
        <p className="text-sm text-slate-400">
          {title}
        </p>

        {Icon && (
          <Icon size={21} style={{ color }} />
        )}
      </div>

      <h2
        className="text-3xl font-bold mt-4"
        style={{ color }}
      >
        {value ?? "—"}
      </h2>

      <p className="text-xs text-slate-500 mt-2">
        {subtitle}
      </p>
    </div>
  );
}