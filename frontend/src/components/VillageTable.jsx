import { useMemo, useState } from "react";
import { Search } from "lucide-react";

const COLORS = {
  "Very Low": "#15803d",
  Low: "#84cc16",
  Moderate: "#eab308",
  High: "#f97316",
  "Very High": "#dc2626",
  Unknown: "#9ca3af",
};

const score = (value) =>
  value == null ? "—" : Number(value).toFixed(4);

export default function VillageTable({ villages = [] }) {
  const [search, setSearch] = useState("");
  const [level, setLevel] = useState("All");
  const [page, setPage] = useState(1);

  const PAGE_SIZE = 15;

  const filtered = useMemo(() => {
    return villages.filter((village) => {
      const matchesSearch = String(
        village.village_name || ""
      )
        .toLowerCase()
        .includes(search.toLowerCase());

      const matchesLevel =
        level === "All" ||
        village.composite_hazard_level === level;

      return matchesSearch && matchesLevel;
    });
  }, [villages, search, level]);

  const totalPages = Math.max(
    1,
    Math.ceil(filtered.length / PAGE_SIZE)
  );

  const currentPage = Math.min(page, totalPages);

  const visible = filtered.slice(
    (currentPage - 1) * PAGE_SIZE,
    currentPage * PAGE_SIZE
  );

  return (
    <div className="panel">
      <h2 className="text-lg font-semibold mb-5">
        Village Hazard Assessments
      </h2>

      <div className="flex flex-wrap gap-3 mb-5">
        <div className="flex items-center gap-2 bg-slate-900
          border border-slate-700 rounded-lg px-3 flex-1">

          <Search size={17} className="text-slate-500" />

          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Search village..."
            className="bg-transparent outline-none py-3 w-full"
          />
        </div>

        <select
          value={level}
          onChange={(e) => {
            setLevel(e.target.value);
            setPage(1);
          }}
          className="bg-slate-900 border border-slate-700
            rounded-lg px-4"
        >
          {["All", ...Object.keys(COLORS)].map((item) => (
            <option key={item}>{item}</option>
          ))}
        </select>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-sm text-left">
          <thead className="text-slate-400 bg-slate-900">
            <tr>
              {[
                "Rank",
                "Village",
                "Susceptibility",
                "Composite Index",
                "Hazard Level",
              ].map((heading) => (
                <th key={heading} className="p-3 whitespace-nowrap">
                  {heading}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {visible.map((village, index) => (
              <tr
                key={`${village.spatial_unit_id}-${index}`}
                className="border-b border-slate-800
                  hover:bg-slate-800/40"
              >
                <td className="p-3">
                  {village.hazard_rank ?? "—"}
                </td>

                <td className="p-3">
                  {village.village_name}
                </td>

                <td className="p-3">
                  {score(village.static_susceptibility_index)}
                </td>

                <td className="p-3 font-semibold">
                  {score(village.composite_hazard_index)}
                </td>

                <td className="p-3">
                  <span
                    className="font-medium"
                    style={{
                      color: COLORS[
                        village.composite_hazard_level
                      ],
                    }}
                  >
                    {village.composite_hazard_level}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        {!visible.length && (
          <p className="text-center text-slate-500 py-8">
            No matching village records.
          </p>
        )}
      </div>

      <div className="flex items-center justify-between mt-5">
        <span className="text-sm text-slate-500">
          {filtered.length} records
        </span>

        <div className="flex items-center gap-3">
          <button
            disabled={currentPage === 1}
            onClick={() => setPage(currentPage - 1)}
            className="bg-slate-800 px-3 py-2 rounded-lg"
          >
            Previous
          </button>

          <span className="text-sm">
            {currentPage} / {totalPages}
          </span>

          <button
            disabled={currentPage === totalPages}
            onClick={() => setPage(currentPage + 1)}
            className="bg-slate-800 px-3 py-2 rounded-lg"
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}