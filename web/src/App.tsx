import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "./api/client";
import type { JobRecord } from "./api/types";
import { AppHeader } from "./components/AppHeader";
import { NewProjectModal } from "./components/NewProjectModal";
import { ToastHost } from "./components/ToastHost";
import { ProjectsPage } from "./pages/ProjectsPage";
import { StudioPage } from "./pages/StudioPage";
import { applyThemeToDom, useAppStore } from "./store/useAppStore";

function readProjectIdFromHash(): string | null {
  const hash = window.location.hash || "";
  const m = hash.match(/^#\/project\/(.+)$/);
  return m ? decodeURIComponent(m[1]) : null;
}

export function App() {
  const queryClient = useQueryClient();
  const theme = useAppStore((s) => s.theme);
  const setJobs = useAppStore((s) => s.setJobs);
  const upsertJob = useAppStore((s) => s.upsertJob);
  const appendJobLog = useAppStore((s) => s.appendJobLog);
  const pushToast = useAppStore((s) => s.pushToast);

  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(() =>
    readProjectIdFromHash(),
  );
  const [newModalOpen, setNewModalOpen] = useState(false);

  // Sync light/dark/system theme
  useEffect(() => {
    applyThemeToDom(theme);
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return;
    const onChange = () => {
      if (useAppStore.getState().theme === "system") {
        applyThemeToDom("system");
      }
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [theme]);

  // Sync browser hash navigation
  useEffect(() => {
    const onHashChange = () => setSelectedProjectId(readProjectIdFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const navigateToProject = (pid: string | null) => {
    setSelectedProjectId(pid);
    window.location.hash = pid ? `#/project/${encodeURIComponent(pid)}` : "#/";
  };

  // Subscribe to Server-Sent Events for real-time job progress & logs
  useEffect(() => {
    let es: EventSource | null = null;
    let reconnectTimer: number | null = null;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      es = new EventSource("/api/events");
      es.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data) as {
            type: string;
            jobs?: JobRecord[];
            job?: JobRecord;
            job_id?: string;
            project_id?: string;
            line?: string;
          };
          if (msg.type === "snapshot" && msg.jobs) {
            setJobs(msg.jobs);
          } else if (msg.type === "job_update" && msg.job) {
            const prev = useAppStore.getState().jobs.find((j) => j.job_id === msg.job?.job_id);
            upsertJob(msg.job);
            if (prev && prev.status !== msg.job.status) {
              if (msg.job.status === "completed") {
                pushToast(`「${msg.job.project_title}」${msg.job.message}`, "success");
              } else if (msg.job.status === "failed") {
                pushToast(`「${msg.job.project_title}」执行失败：${msg.job.error ?? ""}`, "error");
              }
            }
            void queryClient.invalidateQueries({ queryKey: ["projects"] });
            void queryClient.invalidateQueries({ queryKey: ["project", msg.job.project_id] });
          } else if (msg.type === "job_log" && msg.job_id && msg.line) {
            appendJobLog(msg.job_id, msg.line);
          } else if (msg.type === "project_updated" && msg.project_id) {
            void queryClient.invalidateQueries({ queryKey: ["projects"] });
            void queryClient.invalidateQueries({ queryKey: ["project", msg.project_id] });
            void queryClient.invalidateQueries({ queryKey: ["review", msg.project_id] });
          }
        } catch {
          // ignore malformed event
        }
      };
      es.onerror = () => {
        es?.close();
        if (!disposed) {
          reconnectTimer = window.setTimeout(connect, 2500);
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      es?.close();
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
    };
  }, [appendJobLog, pushToast, queryClient, setJobs, upsertJob]);

  const { data: systemInfo } = useQuery({
    queryKey: ["system-info"],
    queryFn: api.getSystemInfo,
    staleTime: 60_000,
  });

  const { data: projects = [], isLoading: loadingProjects } = useQuery({
    queryKey: ["projects"],
    queryFn: api.listProjects,
  });

  const activeProjectTitle = selectedProjectId
    ? projects.find((p) => p.project_id === selectedProjectId)?.title ?? selectedProjectId
    : undefined;

  return (
    <div className="min-h-screen">
      <AppHeader
        activeProjectTitle={activeProjectTitle}
        onBackHome={selectedProjectId ? () => navigateToProject(null) : undefined}
        onOpenNewProject={() => setNewModalOpen(true)}
        onSelectProject={(pid) => navigateToProject(pid)}
      />

      <ToastHost />

      {selectedProjectId ? (
        <StudioPage projectId={selectedProjectId} />
      ) : (
        <ProjectsPage
          projects={projects}
          loading={loadingProjects}
          systemInfo={systemInfo}
          onOpenProject={(pid) => navigateToProject(pid)}
          onOpenNewProject={() => setNewModalOpen(true)}
          onDeleted={() => void queryClient.invalidateQueries({ queryKey: ["projects"] })}
        />
      )}

      <NewProjectModal
        open={newModalOpen}
        systemInfo={systemInfo}
        onClose={() => setNewModalOpen(false)}
        onCreated={(pid) => {
          void queryClient.invalidateQueries({ queryKey: ["projects"] });
          navigateToProject(pid);
        }}
      />
    </div>
  );
}

export default App;
