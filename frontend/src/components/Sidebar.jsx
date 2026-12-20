import {
  Waves,
  LayoutDashboard,
  Map,
  CloudRain,
  History,
  ChartNoAxesCombined,
} from "lucide-react";
import { RadioTower } from "lucide-react";

const items = [
  {
    id: "overview",
    label: "Overview",
    icon: LayoutDashboard,
  },
  {
    id: "map",
    label: "Hazard Map",
    icon: Map,
  },
  {
    id: "environment",
    label: "Environmental Data",
    icon: CloudRain,
  },
  {
    id: "events",
    label: "Historical Events",
    icon: History,
  },
  {
    id: "models",
    label: "Model Analytics",
    icon: ChartNoAxesCombined,
  },
  {
  id: "live",
  label: "Live Monitoring",
  icon: RadioTower,
},
];

export default function Sidebar({
  active,
  setActive,
  connected,
}) {
  return (
    <aside className="hidden md:flex w-64 shrink-0 flex-col
      bg-[#111827] border-r border-slate-800 p-5">

      <div className="flex items-center gap-3 mb-10">
        <div className="bg-cyan-500/15 p-3 rounded-xl">
          <Waves className="text-cyan-400" size={26} />
        </div>

        <div>
          <h1 className="text-xl font-bold text-cyan-400">
            FloodWatch
          </h1>

          <p className="text-xs text-slate-500">
            Geospatial Intelligence
          </p>
        </div>
      </div>

      <nav className="space-y-2">
        {items.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActive(id)}
            className={`flex items-center gap-3 w-full
              px-4 py-3 rounded-lg text-sm text-left
              transition-colors ${
                active === id
                  ? "bg-cyan-500/10 text-cyan-400"
                  : "text-slate-400 hover:bg-slate-800"
              }`}
          >
            <Icon size={19} />
            {label}
          </button>
        ))}
      </nav>

      <div className="mt-auto pt-10">
        <div className="border-t border-slate-800 pt-5">
          <p className="text-xs text-slate-500 mb-2">
            MONITORED REGION
          </p>

          <p className="font-semibold">Chamoli</p>

          <p className="text-sm text-slate-400">
            Uttarakhand, India
          </p>

          <div className="flex items-center gap-2 mt-5">
            <span
              className={`w-2 h-2 rounded-full ${
                connected ? "bg-green-400" : "bg-red-400"
              }`}
            />

            <span className="text-xs text-slate-400">
              {connected
                ? "Backend connected"
                : "Backend unavailable"}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}