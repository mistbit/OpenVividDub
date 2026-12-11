export type TabKey = "overview" | "projects" | "studio" | "queue" | "system";
export type ProjectFilterMode = "all" | "active" | "done";

export const TAB_META: Record<Exclude<TabKey, "studio">, { group: string; page: string }> = {
  overview: { group: "工作总览", page: "工作室概览" },
  projects: { group: "制作与项目", page: "全部项目" },
  queue: { group: "算力与任务", page: "算力任务队列" },
  system: { group: "系统与引擎", page: "本地引擎与环境" },
};

export interface ParsedRoute {
  tab: TabKey;
  projectId: string | null;
  filter?: ProjectFilterMode;
}

export function parseHashRoute(hash: string): ParsedRoute {
  const raw = (hash || "").replace(/^#\/?/, "");
  const [pathPart, queryPart] = raw.split("?");
  const q = new URLSearchParams(queryPart || "");

  if (pathPart.startsWith("project/")) {
    const encodedId = pathPart.slice("project/".length);
    if (encodedId) {
      try {
        return { tab: "studio", projectId: decodeURIComponent(encodedId) };
      } catch {
        return { tab: "studio", projectId: encodedId };
      }
    }
  }

  if (pathPart === "projects") {
    const f = q.get("filter");
    const filter: ProjectFilterMode | undefined =
      f === "all" || f === "active" || f === "done" ? f : undefined;
    return { tab: "projects", projectId: null, filter };
  }

  if (pathPart === "queue") {
    return { tab: "queue", projectId: null };
  }

  if (pathPart === "system") {
    return { tab: "system", projectId: null };
  }

  return { tab: "overview", projectId: null };
}

export function buildHashRoute(
  tab: TabKey,
  params?: { projectId?: string | null; filter?: ProjectFilterMode },
): string {
  if (tab === "studio" && params?.projectId) {
    return `#/project/${encodeURIComponent(params.projectId)}`;
  }
  if (tab === "projects") {
    if (params?.filter && params.filter !== "all") {
      return `#/projects?filter=${params.filter}`;
    }
    return "#/projects";
  }
  if (tab === "queue") return "#/queue";
  if (tab === "system") return "#/system";
  return "#/overview";
}
