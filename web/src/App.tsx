import { useEffect, useRef, useState } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

type Person = {
  id: string;
  name: string;
  role?: string | null;
  affiliation?: string | null;
  category?: string | null;
  topics?: string[];
  research_interests?: string[];
  methods?: string[];
  keywords?: string[];
  summary?: string;
  image_url?: string | null;
  profile_url?: string | null;
  links?: Record<string, string>;
  scholar_publications?: string[];
  score?: number;
};

type IndexPayload = {
  collection: string;
  count: number;
  dim: number;
  distance: string;
  points: (Person & { _embedding_text?: string; _snapshot?: string })[];
};

const EXAMPLES = [
  "who works on retrieval evaluation?",
  "multimodal time-series for healthcare",
  "agentic AI in education",
  "RAG benchmarks",
];

function initials(name: string) {
  return name
    .replace(/^(Dr\.|Prof\.|Prof\. Dr\.)\s+/i, "")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((w) => w[0])
    .join("")
    .toUpperCase();
}

export default function App() {
  return (
    <div className="mx-auto min-h-screen w-full max-w-6xl px-6 py-10">
      <header className="mb-8 flex items-end justify-between border-b border-border pb-6">
        <div>
          <p className="text-xs uppercase tracking-[0.25em] text-muted-foreground">
            Agentic Systems Lab · ETH Zürich
          </p>
          <h1 className="mt-2 font-heading text-3xl">asl-rag</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Find a lab member by what they work on.
          </p>
        </div>
      </header>

      <Tabs defaultValue="search">
        <TabsList>
          <TabsTrigger value="search">Search</TabsTrigger>
          <TabsTrigger value="index">Vector store</TabsTrigger>
        </TabsList>

        <TabsContent value="search">
          <SearchView />
        </TabsContent>
        <TabsContent value="index">
          <IndexView />
        </TabsContent>
      </Tabs>
    </div>
  );
}

/* ──────────────────────── Search ──────────────────────── */

function SearchView() {
  const [query, setQuery] = useState("");
  const [people, setPeople] = useState<Person[]>([]);
  const [answer, setAnswer] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  async function ask(q: string) {
    setBusy(true);
    setError(null);
    setAnswer("");
    setPeople([]);
    abortRef.current?.abort();
    abortRef.current = new AbortController();

    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, k: 8 }),
        signal: abortRef.current.signal,
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const evt = JSON.parse(line);
          if (evt.type === "people") setPeople(evt.people);
          else if (evt.type === "delta") setAnswer((a) => a + evt.text);
        }
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const q = query.trim();
          if (q) ask(q);
        }}
        className="flex gap-2"
      >
        <Input
          autoFocus
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          disabled={busy}
          placeholder="who works on multimodal time-series?"
        />
        <Button
          type="submit"
          variant="default"
          disabled={busy || !query.trim()}
        >
          {busy ? "Asking…" : "Ask"}
        </Button>
      </form>

      {!answer && !people.length && !busy && (
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <Button
              key={ex}
              type="button"
              variant="outline"
              size="sm"
              onClick={() => {
                setQuery(ex);
                ask(ex);
              }}
            >
              {ex}
            </Button>
          ))}
        </div>
      )}

      {error && (
        <Card className="border border-error/30 bg-error/5">
          <CardContent className="p-3 text-sm text-error">{error}</CardContent>
        </Card>
      )}

      {(answer || (busy && people.length === 0)) && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Answer</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="whitespace-pre-wrap text-[15px] leading-relaxed">
              {answer}
              {busy && (
                <span className="ml-0.5 inline-block animate-pulse">▍</span>
              )}
            </div>
          </CardContent>
        </Card>
      )}

      {people.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              Top matches · {people.length}
            </CardTitle>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead className="w-[60px]">#</TableHead>
                  <TableHead></TableHead>
                  <TableHead>Name</TableHead>
                  <TableHead className="hidden md:table-cell">Role</TableHead>
                  <TableHead className="hidden lg:table-cell">
                    Interests
                  </TableHead>
                  <TableHead className="hidden md:table-cell">Links</TableHead>
                  <TableHead className="text-right">Score</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {people.map((p, i) => (
                  <TableRow key={p.id}>
                    <TableCell className="text-xs text-muted-foreground">
                      {i + 1}
                    </TableCell>
                    <TableCell>
                      <Avatar className="h-10 w-10">
                        {p.image_url && (
                          <AvatarImage src={p.image_url} alt={p.name} />
                        )}
                        <AvatarFallback>{initials(p.name)}</AvatarFallback>
                      </Avatar>
                    </TableCell>
                    <TableCell>
                      <a
                        href={p.profile_url ?? "#"}
                        target="_blank"
                        rel="noreferrer"
                        className="font-medium text-primary hover:underline"
                      >
                        {p.name}
                      </a>
                      {p.summary && (
                        <p className="mt-0.5 line-clamp-2 max-w-md text-xs text-muted-foreground">
                          {p.summary}
                        </p>
                      )}
                    </TableCell>
                    <TableCell className="hidden text-sm text-muted-foreground md:table-cell">
                      <div>{p.role ?? "—"}</div>
                      <div className="text-xs">{p.affiliation ?? ""}</div>
                    </TableCell>
                    <TableCell className="hidden lg:table-cell">
                      <TagRow items={p.research_interests ?? []} max={3} />
                    </TableCell>
                    <TableCell className="hidden md:table-cell">
                      <LinkRow links={p.links ?? {}} />
                    </TableCell>
                    <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                      {p.score != null ? p.score.toFixed(3) : "—"}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

/* ──────────────────────── Vector store ──────────────────────── */

function IndexView() {
  const [data, setData] = useState<IndexPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    fetch("/api/people")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error)
    return (
      <Card className="border border-error/30 bg-error/5">
        <CardContent className="p-3 text-sm text-error">
          Failed to load index: {error}
        </CardContent>
      </Card>
    );

  if (!data)
    return (
      <p className="text-sm text-muted-foreground">Loading index…</p>
    );

  const filtered = data.points.filter((p) => {
    if (!filter.trim()) return true;
    const f = filter.toLowerCase();
    return (
      p.name.toLowerCase().includes(f) ||
      (p.role ?? "").toLowerCase().includes(f) ||
      (p.affiliation ?? "").toLowerCase().includes(f) ||
      (p.research_interests ?? []).some((t) => t.toLowerCase().includes(f)) ||
      (p.keywords ?? []).some((t) => t.toLowerCase().includes(f))
    );
  });

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Collection" value={data.collection} mono />
        <Stat label="Points" value={String(data.count)} />
        <Stat label="Dimensions" value={String(data.dim)} />
        <Stat
          label="Distance"
          value={data.distance.replace("Distance.", "")}
        />
      </div>

      <Input
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
        placeholder="filter by name, role, interest, keyword…"
      />

      <Card>
        <CardContent className="p-0">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-[40px]"></TableHead>
                <TableHead className="w-[60px]"></TableHead>
                <TableHead>Name</TableHead>
                <TableHead>Role</TableHead>
                <TableHead>Affiliation</TableHead>
                <TableHead className="text-right">Interests</TableHead>
                <TableHead className="text-right">Methods</TableHead>
                <TableHead className="text-right">Pubs</TableHead>
                <TableHead className="text-right">Embed chars</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {filtered.map((p) => {
                const isOpen = expanded === p.id;
                return (
                  <>
                    <TableRow
                      key={p.id}
                      onClick={() => setExpanded(isOpen ? null : p.id)}
                      className="cursor-pointer"
                    >
                      <TableCell className="text-muted-foreground">
                        {isOpen ? "▾" : "▸"}
                      </TableCell>
                      <TableCell>
                        <Avatar className="h-8 w-8">
                          {p.image_url && (
                            <AvatarImage src={p.image_url} alt={p.name} />
                          )}
                          <AvatarFallback className="text-[10px]">
                            {initials(p.name)}
                          </AvatarFallback>
                        </Avatar>
                      </TableCell>
                      <TableCell className="font-medium">{p.name}</TableCell>
                      <TableCell className="text-sm text-muted-foreground">
                        {p.role ?? "—"}
                      </TableCell>
                      <TableCell className="text-sm text-muted-foreground">
                        {p.affiliation ?? "—"}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                        {(p.research_interests ?? []).length}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                        {(p.methods ?? []).length}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                        {(p.scholar_publications ?? []).length}
                      </TableCell>
                      <TableCell className="text-right font-mono text-xs tabular-nums text-muted-foreground">
                        {(p._embedding_text ?? "").length}
                      </TableCell>
                    </TableRow>
                    {isOpen && (
                      <TableRow key={p.id + "-detail"}>
                        <TableCell colSpan={9} className="bg-muted/30 p-6">
                          <PersonDetail p={p} />
                        </TableCell>
                      </TableRow>
                    )}
                  </>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>

      <p className="text-xs text-muted-foreground">
        Showing {filtered.length} of {data.points.length}. Click a row to
        inspect the exact text that was embedded.
      </p>
    </div>
  );
}

/* ──────────────────────── Bits ──────────────────────── */

function Stat({
  label,
  value,
  mono,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="rounded-md border border-border bg-background px-3 py-2">
      <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <p className={mono ? "mt-1 font-mono text-sm" : "mt-1 text-sm"}>
        {value}
      </p>
    </div>
  );
}

function TagRow({ items, max = 5 }: { items: string[]; max?: number }) {
  if (!items.length) return <span className="text-xs text-muted-foreground">—</span>;
  return (
    <div className="flex flex-wrap gap-1">
      {items.slice(0, max).map((t) => (
        <Badge key={t} variant="secondary" className="text-[11px]">
          {t}
        </Badge>
      ))}
      {items.length > max && (
        <span className="text-[11px] text-muted-foreground">
          +{items.length - max}
        </span>
      )}
    </div>
  );
}

function LinkRow({ links }: { links: Record<string, string> }) {
  const entries = Object.entries(links);
  if (!entries.length) return <span className="text-xs text-muted-foreground">—</span>;
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-xs">
      {entries.map(([kind, href]) => (
        <a
          key={kind}
          href={href}
          target="_blank"
          rel="noreferrer"
          className="text-primary underline-offset-2 hover:underline"
          onClick={(e) => e.stopPropagation()}
        >
          {kind}
        </a>
      ))}
    </div>
  );
}

function PersonDetail({
  p,
}: {
  p: Person & { _embedding_text?: string };
}) {
  return (
    <div className="grid gap-6 md:grid-cols-[1fr_1fr]">
      <div className="flex gap-4">
        <Avatar className="h-16 w-16">
          {p.image_url && <AvatarImage src={p.image_url} alt={p.name} />}
          <AvatarFallback>{initials(p.name)}</AvatarFallback>
        </Avatar>
        <div className="space-y-3 text-sm">
          <div>
            <p className="font-heading text-lg">{p.name}</p>
            <p className="text-xs text-muted-foreground">
              {[p.role, p.affiliation].filter(Boolean).join(" · ")}
            </p>
          </div>
          {p.summary && <p className="text-muted-foreground">{p.summary}</p>}
          <Field label="Topics (from lab page)">
            <TagRow items={p.topics ?? []} max={20} />
          </Field>
          <Field label="Research interests">
            <TagRow items={p.research_interests ?? []} max={20} />
          </Field>
          <Field label="Methods">
            <TagRow items={p.methods ?? []} max={20} />
          </Field>
          <Field label="Keywords">
            <TagRow items={p.keywords ?? []} max={30} />
          </Field>
          <Field label="Links">
            <LinkRow links={p.links ?? {}} />
          </Field>
          {(p.scholar_publications?.length ?? 0) > 0 && (
            <Field label={`Publications (${p.scholar_publications!.length})`}>
              <ul className="space-y-0.5 text-xs text-muted-foreground">
                {p.scholar_publications!.map((t, i) => (
                  <li key={i}>· {t}</li>
                ))}
              </ul>
            </Field>
          )}
        </div>
      </div>
      <div>
        <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
          Embedded text (the document this person's vector represents)
        </p>
        <pre className="mt-1 max-h-[460px] overflow-auto whitespace-pre-wrap rounded-md border border-border bg-background p-3 font-mono text-[11px] leading-relaxed">
{p._embedding_text || "(empty)"}
        </pre>
      </div>
    </div>
  );
}

function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <p className="text-[10px] uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <div className="mt-0.5">{children}</div>
    </div>
  );
}
