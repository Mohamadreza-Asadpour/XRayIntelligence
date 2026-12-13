import { Server, ShieldCheck, Sliders } from "lucide-react";
import { SectionHeader } from "../components/ui";
import { useApiData } from "../hooks/useApi";
import { api } from "../services/api";

function Row({ k, v, mono = true }: { k: string; v: string | number | boolean | undefined; mono?: boolean }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-ink-700/40 py-2 last:border-0">
      <span className="text-sm text-slate-400">{k}</span>
      <span className={`text-right text-sm text-slate-200 ${mono ? "font-mono" : ""}`}>
        {String(v ?? "—")}
      </span>
    </div>
  );
}

export default function SettingsPage() {
  const system = useApiData(api.systemInfo);
  const health = useApiData(api.health, 15000);

  return (
    <div className="animate-fade-up space-y-8">
      <section className="grid gap-6 lg:grid-cols-2">
        <div>
          <SectionHeader title="API configuration" subtitle="Resolved server-side settings (read-only)" right={<Server className="h-4 w-4 text-slate-600" />} />
          <div className="panel px-4 py-2">
            <Row k="API base URL" v="/api/v1 (same origin)" mono={false} />
            <Row k="Backend version" v={system.data?.version} />
            <Row k="Environment" v={system.data?.environment} />
            <Row k="Python" v={system.data?.python_version} />
            <Row k="PyTorch" v={system.data?.torch_version} />
            <Row k="Device" v={`${system.data?.device.resolved} (cuda: ${system.data?.device.cuda_available})`} />
            <Row k="CPU count" v={system.data?.device.cpu_count} />
            <Row k="Database engine" v={system.data?.database.engine} />
            <Row k="Registry path" v={system.data?.registry.path} />
            <Row k="Interactive API docs" v="/docs · /redoc" mono={false} />
          </div>
        </div>

        <div>
          <SectionHeader title="Upload limits" subtitle="Enforced by the backend on every request" right={<Sliders className="h-4 w-4 text-slate-600" />} />
          <div className="panel px-4 py-2">
            <Row k="Max upload size" v={`${system.data?.limits.upload_max_size_mb} MB`} />
            <Row k="Min dimensions" v={`${system.data?.limits.upload_min_image_dim} px`} />
            <Row k="Max dimensions" v={`${system.data?.limits.upload_max_image_dim} px`} />
            <Row k="Accepted formats" v={system.data?.supported_formats.join(", ")} />
            <Row k="Store original images" v={String(system.data?.limits.keep_uploaded_images)} />
            <Row k="Visualization retention" v={`${system.data?.limits.visualization_retention_days} days`} />
            <Row k="Health checks" v={JSON.stringify(health.data?.checks ?? {})} />
          </div>
          <p className="mt-2 px-1 text-[11px] leading-relaxed text-slate-500">
            Change limits via <code className="font-mono text-accent-300">MEDVISION_</code>-prefixed
            environment variables (see <code className="font-mono">.env.example</code>).
          </p>
        </div>
      </section>

      <section>
        <SectionHeader title="Research disclaimer" subtitle="Displayed across the platform and attached to every API response" right={<ShieldCheck className="h-4 w-4 text-slate-600" />} />
        <div className="panel space-y-3 border-signal-warn/30 p-4 text-sm leading-relaxed text-slate-300">
          <p className="font-semibold text-signal-warn">RESEARCH USE ONLY — NOT A MEDICAL DEVICE.</p>
          <p>{system.data?.disclaimer}</p>
          <ul className="list-inside list-disc space-y-1 text-xs text-slate-400">
            <li>Predictions are statistical model outputs without clinical validation.</li>
            <li>Grad-CAM explains the model, not the patient; highlighted regions are not findings.</li>
            <li>Confidence bands describe output decisiveness, never correctness.</li>
            <li>Models inherit dataset biases (demographics, scanners, preprocessing pipelines).</li>
            <li>Distribution shift can silently degrade performance — validate locally before any use.</li>
          </ul>
        </div>
      </section>
    </div>
  );
}
