import React, { useState, useRef, useEffect } from 'react';
import {
  Plus,
  Home,
  FolderKanban,
  Bot,
  Cpu,
  GitBranch,
  Database,
  BookOpen,
  ShieldAlert,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Search,
  PanelLeft,
  Settings,
  Moon,
  Sun,
  Folder,
  ChevronDown,
  Upload,
  ArrowRight,
  Sparkles,
  FileSpreadsheet,
  PieChart,
  Users,
  Wand2,
  LayoutDashboard,
  Check,
  Eye,
  Layers,
  Info,
  X,
  CornerDownLeft,
  Clock,
  Activity,
  FileText,
  Compass,
  GraduationCap,
  SlidersHorizontal,
  Terminal,
  Crosshair,
  Gauge,
  Split,
  AlertTriangle,
  FlaskConical,
  Code2,
  GitCommit,
  Table2,
  TrendingUp,
  CheckCircle2,
  Copy
} from 'lucide-react';

// Inject Google Fonts for the editorial serif ("Newsreader") and clean UI sans ("Plus Jakarta Sans")
const FontInjector = () => (
  <style>{`
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    .font-serif-editorial {
      font-family: 'Newsreader', 'Instrument Serif', Georgia, serif;
    }
    .font-sans-ui {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .font-mono-code {
      font-family: 'JetBrains Mono', monospace;
    }

    @keyframes pulse-ring {
      0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(200, 90, 50, 0.7); }
      70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(200, 90, 50, 0); }
      100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(200, 90, 50, 0); }
    }
    .callout-pulse {
      animation: pulse-ring 2s infinite;
    }
  `}</style>
);

const PROJECTS = [
  { id: 'churn', name: 'Churn', branch: 'exp/lightgbm-cost-v3', target: 'is_churn_30d', badge: 'Active', datasets: 3, models: 4 },
  { id: 'bnpl', name: 'BNPL Credit Scoring', branch: 'main/oot-calib', target: 'default_90d', badge: 'v2.1', datasets: 4, models: 6 },
  { id: 'ltv', name: 'Q4 LTV Forecast', branch: 'feat/quantile-reg', target: 'ltv_12m_eur', badge: 'Draft', datasets: 2, models: 2 },
  { id: 'pricing', name: 'Dynamic Pricing Engine', branch: 'prod/bandit-v1', target: 'conversion_lift', badge: 'Prod', datasets: 5, models: 4 },
];

const MODES = [
  { id: 'Model', label: 'Model', icon: BarChart3, desc: 'Train, cross-validate & tune estimators' },
  { id: 'Plan', label: 'Plan', icon: Compass, desc: 'Scope validation strategy & EV payout matrix' },
  { id: 'Report', label: 'Report', icon: FileText, desc: 'Generate SHAP diagnostics & calibration plots' },
  { id: 'Analyze', label: 'Analyze', icon: PieChart, desc: 'Cohort drift, PSI & feature distributions' },
  { id: 'Prepare', label: 'Prepare', icon: SlidersHorizontal, desc: 'Point-in-time joins & feature engineering' },
  { id: 'Learn', label: 'Learn', icon: GraduationCap, desc: 'Audit temporal leakage & collinearity' },
];

const STARTER_PROMPTS = [
  {
    id: 'churn',
    label: 'Train cost-sensitive LightGBM',
    originalLabel: 'Predict churn',
    mode: 'Model',
    icon: Sparkles,
    tag: 'PR-AUC + EV',
    prompt: 'Train a 5-fold TimeSeriesSplit LightGBM classifier on @customers_q3.parquet predicting is_churn_30d; optimize custom Expected Value where a retention call costs €8 and saves €110 at 35% conversion.'
  },
  {
    id: 'leakage',
    label: 'Audit target leakage & drift',
    originalLabel: 'Analyse my sales',
    mode: 'Learn',
    icon: ShieldAlert,
    tag: 'PSI + SHAP',
    prompt: 'Run a temporal leakage and Population Stability Index (PSI) audit across @customers_q3.parquet and @support_events.duckdb relative to the cutoff timestamp.'
  },
  {
    id: 'segments',
    label: 'UMAP + HDBSCAN behavioral clusters',
    originalLabel: 'Find customer segments',
    mode: 'Analyze',
    icon: Users,
    tag: 'Unsupervised',
    prompt: 'Embed customer RFM and usage velocity features using UMAP + HDBSCAN to isolate high-LTV cohorts with elevated 30-day churn sensitivity.'
  },
  {
    id: 'clean',
    label: 'Point-in-time feature join',
    originalLabel: 'Clean or combine files',
    mode: 'Prepare',
    icon: Wand2,
    tag: 'DuckDB SQL',
    prompt: 'Generate a point-in-time accurate ASOF JOIN between @customers_q3.parquet and @tx_history_2026.duckdb with rolling 7d/30d/90d velocity aggregations.'
  },
  {
    id: 'dashboard',
    label: 'Calibration & profit curve report',
    originalLabel: 'Weekly dashboard',
    mode: 'Report',
    icon: LayoutDashboard,
    tag: 'Eval Suite',
    prompt: 'Plot precision-recall curves, reliability calibration diagrams, and cumulative net-profit decile tables comparing run_042 vs run_041.'
  }
];

const SAMPLE_DATASETS = [
  {
    id: 'd1',
    name: 'customers_q3.parquet',
    rows: '142.4k rows',
    cols: '38 cols',
    split: '2026-01 → 2026-09',
    size: '18.4 MB',
    connected: true,
    schemaPreview: ['customer_id (UUID)', 'as_of_date (TIMESTAMP)', 'is_churn_30d (INT8)', 'mrr_eur (FLOAT64)', 'usage_delta_14d (FLOAT32)']
  },
  {
    id: 'd2',
    name: 'tx_history_2026.duckdb',
    rows: '1.18M rows',
    cols: '14 cols',
    split: 'Event stream',
    size: '94.2 MB',
    connected: true,
    schemaPreview: ['tx_id (UUID)', 'customer_id (UUID)', 'tx_timestamp (TIMESTAMP)', 'amount_eur (DECIMAL)', 'payment_status (ENUM)']
  },
  {
    id: 'd3',
    name: 'support_events_raw.csv',
    rows: '29.1k rows',
    cols: '11 cols',
    split: '⚠️ Has post-cutoff ts',
    size: '4.1 MB',
    connected: false,
    schemaPreview: ['ticket_id (INT64)', 'last_support_call_ts (TIMESTAMP)', 'cancellation_reason (VARCHAR)', 'csat_score (INT8)']
  },
];

const EXPERIMENT_RUNS = [
  {
    id: 'run_042',
    model: 'LightGBM + Optuna (Cost-Weighted)',
    features: '36 feats (2 leaked dropped)',
    prAuc: '0.742',
    rocAuc: '0.889',
    recallTop10: '68.4%',
    expectedValue: '+€18,420',
    status: 'Best',
    duration: '14.2s',
    promptFork: 'Inspect SHAP interaction values for run_042 (LightGBM) and test isotonic probability calibration on the out-of-time fold.'
  },
  {
    id: 'run_041',
    model: 'CatBoost Classifier (Default)',
    features: '36 feats',
    prAuc: '0.718',
    rocAuc: '0.871',
    recallTop10: '64.1%',
    expectedValue: '+€15,890',
    status: 'Completed',
    duration: '22.8s',
    promptFork: 'Compare false-positive cohorts between run_042 (LightGBM) and run_041 (CatBoost) in the top 15% risk decile.'
  },
  {
    id: 'run_039',
    model: 'Logistic Regression (L1 Saga + Splines)',
    features: '24 feats',
    prAuc: '0.645',
    rocAuc: '0.812',
    recallTop10: '52.0%',
    expectedValue: '+€9,140',
    status: 'Baseline',
    duration: '2.1s',
    promptFork: 'Export L1 odds ratios from run_039 as an interpretable scorecard baseline alongside LightGBM.'
  }
];

const CALLOUTS = [
  {
    id: 1,
    title: '1. Removed Redundant Top Tabs → Added Kernel & Git Telemetry',
    before: '"Overview | Projects 4 | Activity" floated awkwardly below the header and duplicated sidebar navigation.',
    after: 'Top bar now surfaces live DS/MLE telemetry: Active Project & Git experiment branch (exp/lightgbm-cost-v3), Python 3.11 + GPU compute status, and ⌘K command palette.',
    position: 'top-[12px] left-[520px]'
  },
  {
    id: 2,
    title: '2. ML-Aware Sidebar (DAG, Feature Store, Leakage Warnings)',
    before: 'Ephemeral chat history with typos sat at the top of the sidebar above core project tools.',
    after: 'Structured around the ML lifecycle: Workflow DAG, Solution & Data (3 tables), Notebook (.ipynb), Leakage & Features (with active warning badges), and Experiment Registry.',
    position: 'top-[245px] left-[228px]'
  },
  {
    id: 3,
    title: '3. Pin Target, Validation Split & Cost Matrix in Composer',
    before: 'Users had to type out validation strategies, target columns, and business payouts in prose every time.',
    after: 'Interactive technical Spec Bar inside the composer lets DS/MLEs pin Target (is_churn_30d), CV Strategy (5-Fold TimeSeriesSplit), Business Metric (PR-AUC + EV), and Strict Leakage Guard.',
    position: 'top-[265px] left-[325px]'
  },
  {
    id: 4,
    title: '4. Schema-Aware Data Chips (@table + Row/Col Telemetry)',
    before: '"Connect data" looked like static plain text with zero visibility into attached tables or schemas.',
    after: 'Shows attached Parquet/DuckDB tables with row/column counts, temporal range, and one-click schema inspection.',
    position: 'top-[405px] left-[360px]'
  },
  {
    id: 5,
    title: '5. Active Dataset Health & Temporal Leakage Audit Strip',
    before: 'Large empty void below the prompt box gave zero visibility into the current project state.',
    after: 'Surfaces immediate diagnostic cards: Positive class balance (8.4%), Out-of-Time split cutoff, and 2 automatically flagged target-leakage columns.',
    position: 'top-[540px] left-[320px]'
  },
  {
    id: 6,
    title: '6. Live Experiment Leaderboard & One-Click Prompt Forking',
    before: 'No way to see how the latest model iterations performed without leaving the home screen.',
    after: 'Compact experiment table comparing PR-AUC, Recall@Top10%, and Net € Expected Value across runs—with one-click "Fork in Prompt" or "SHAP".',
    position: 'top-[655px] right-[290px]'
  }
];

export default function App() {
  // UI Comparison Mode: 'dsmle' (DS/MLE Pro View) | 'minimal' (Clean Minimal) | 'original' (Before)
  const [viewVersion, setViewVersion] = useState('dsmle');
  const [showCallouts, setShowCallouts] = useState(true);
  const [activeCallout, setActiveCallout] = useState(null);
  const [darkMode, setDarkMode] = useState(false);

  // Interactive DS/MLE Workspace States
  const [activeSidebarItem, setActiveSidebarItem] = useState('Home');
  const [selectedProject, setSelectedProject] = useState(PROJECTS[0]);
  const [projectDropdownOpen, setProjectDropdownOpen] = useState(false);
  const [selectedMode, setSelectedMode] = useState('Model');
  const [promptText, setPromptText] = useState('');
  const [datasets, setDatasets] = useState(SAMPLE_DATASETS);
  const [dataPopoverOpen, setDataPopoverOpen] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);
  const [searchModalOpen, setSearchModalOpen] = useState(false);

  // DS/MLE Spec Pinning States
  const [targetColumn, setTargetColumn] = useState('is_churn_30d');
  const [cvStrategy, setCvStrategy] = useState('TimeSeriesSplit (5-fold)');
  const [evalMetric, setEvalMetric] = useState('PR-AUC + EV (€8 / €110)');
  const [leakageGuardStrict, setLeakageGuardStrict] = useState(true);
  const [computeTier, setComputeTier] = useState('4x A10G • Py3.11');
  const [droppedLeakageCols, setDroppedLeakageCols] = useState(false);

  const textareaRef = useRef(null);

  const triggerToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => setToastMessage(null), 3400);
  };

  const handleStarterClick = (starter) => {
    setSelectedMode(starter.mode);
    setPromptText(starter.prompt);
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
    triggerToast(`Loaded DS workflow: "${starter.label}"`);
  };

  const toggleDataset = (id) => {
    setDatasets(prev =>
      prev.map(d => (d.id === id ? { ...d, connected: !d.connected } : d))
    );
  };

  const connectedDatasets = datasets.filter(d => d.connected);

  const handleDraftSolution = () => {
    if (!promptText.trim()) {
      triggerToast('Tip: Select a DS template pill or describe your modeling hypothesis first!');
      return;
    }
    setIsSubmitting(true);
    setTimeout(() => {
      setIsSubmitting(false);
      triggerToast(
        `Dispatched ${selectedMode} DAG on ${computeTier} (Target: ${targetColumn}, CV: ${cvStrategy})`
      );
    }, 900);
  };

  // Keyboard shortcut Cmd+Enter / Cmd+K
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setSearchModalOpen(prev => !prev);
      }
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault();
        handleDraftSolution();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  });

  const isPolished = viewVersion !== 'original';
  const isDsPro = viewVersion === 'dsmle';

  return (
    <div
      className={`font-sans-ui h-screen w-full overflow-hidden flex select-none relative transition-colors duration-300 ${
        darkMode
          ? 'bg-[#161513] text-[#F2EFE9]'
          : 'bg-[#FAF9F6] text-[#1F1E1B]'
      }`}
    >
      <FontInjector />

      {/* Subtle Warm Ambient Radial Gradient */}
      {!darkMode && (
        <div
          className="pointer-events-none fixed inset-0 z-0"
          style={{
            background:
              'radial-gradient(circle at 60% 22%, rgba(200, 90, 50, 0.05) 0%, rgba(217, 145, 95, 0.02) 38%, transparent 70%)'
          }}
        />
      )}

      {/* =========================================================
          LEFT SIDEBAR (DS/MLE Structured Lifecycle vs Original)
         ========================================================= */}
      <aside
        className={`w-[252px] shrink-0 h-full flex flex-col border-r z-20 transition-colors ${
          darkMode
            ? 'bg-[#1C1B18] border-[#2C2A26]'
            : 'bg-[#F3F1EC] border-[#E6E4DD]'
        }`}
      >
        {/* Brand Header */}
        <div className="h-12 px-3.5 flex items-center justify-between border-b border-transparent">
          <div className="flex items-center gap-2.5 cursor-pointer group">
            <div className="w-6 h-6 rounded-[6px] bg-[#C85A32] flex items-center justify-center text-white font-bold text-[11px] tracking-tight shadow-xs group-hover:bg-[#B04B25] transition-colors">
              DC
            </div>
            <span className="font-serif-editorial font-medium text-[19px] tracking-tight">
              DCLab
            </span>
            {isPolished && (
              <span
                className={`text-[10px] font-mono-code px-1.5 py-0.2 rounded border ${
                  darkMode
                    ? 'bg-[#262420] border-[#36332D] text-[#A6A29A]'
                    : 'bg-[#EAE7E0] border-[#DCD8CE] text-[#5C5952]'
                }`}
              >
                MLE
              </span>
            )}
          </div>
          <button
            onClick={() => triggerToast('Sidebar collapse toggled')}
            className={`p-1.5 rounded-md transition-colors ${
              darkMode ? 'hover:bg-[#2C2A26] text-[#9E9B93]' : 'hover:bg-[#E6E3DC] text-[#6E6B63]'
            }`}
            title="Toggle Sidebar"
          >
            <PanelLeft className="w-4 h-4" />
          </button>
        </div>

        {/* Primary New Experiment / Analysis Action */}
        <div className="px-3 py-2">
          {isPolished ? (
            <button
              onClick={() => {
                setPromptText('');
                triggerToast('Initialized new experiment session');
              }}
              className={`w-full flex items-center justify-between px-3 py-2 rounded-[8px] text-[13px] font-medium border transition-all shadow-2xs cursor-pointer ${
                darkMode
                  ? 'bg-[#25231F] border-[#36332E] hover:bg-[#2E2B26] text-[#F2EFE9]'
                  : 'bg-[#FAF9F5] border-[#E2DFD7] hover:border-[#CFCBC0] hover:bg-white text-[#2B2925]'
              }`}
            >
              <span className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full bg-[#C85A32]/15 text-[#C85A32] flex items-center justify-center">
                  <Plus className="w-3 h-3 stroke-[2.5]" />
                </span>
                New experiment
              </span>
              <kbd
                className={`text-[10px] font-mono-code px-1.5 py-0.5 rounded ${
                  darkMode ? 'bg-[#1A1917] text-[#8C887F]' : 'bg-[#F0EDE6] text-[#7A766E]'
                }`}
              >
                ⌘N
              </kbd>
            </button>
          ) : (
            <button className="w-full flex items-center gap-2 px-2 py-1.5 text-[13px] text-[#4A4842] hover:bg-[#E6E3DC] rounded-md">
              <span className="w-4 h-4 rounded-full bg-[#C85A32] text-white flex items-center justify-center text-[11px]">
                +
              </span>
              <span>New chat</span>
            </button>
          )}
        </div>

        {/* SIDEBAR NAVIGATION */}
        {isPolished ? (
          <div className="flex-1 overflow-y-auto px-2.5 space-y-5 py-2">
            {/* SECTION 1: WORKSPACE */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Workspace
                </span>
              </div>
              <nav className="space-y-0.5">
                {[
                  { id: 'Home', label: 'Workbench Home', icon: Home },
                  { id: 'FeatureStore', label: 'Feature Store', icon: Table2, badge: '38 feats' },
                  { id: 'Intern', label: 'Autonomous Agent', icon: Bot, badge: '1 job', highlightBadge: true },
                  { id: 'Compute', label: 'Compute & Jobs', icon: Cpu, badge: '4x A10G' },
                ].map(item => {
                  const Icon = item.icon;
                  const active = activeSidebarItem === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveSidebarItem(item.id)}
                      className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[13px] transition-all cursor-pointer ${
                        active
                          ? darkMode
                            ? 'bg-[#2D2A25] text-white font-medium shadow-2xs'
                            : 'bg-[#E6E3DC] text-[#1C1B18] font-medium'
                          : darkMode
                          ? 'text-[#A6A29A] hover:bg-[#25231F] hover:text-[#EAE6DF]'
                          : 'text-[#57544E] hover:bg-[#EAE7E0]/70 hover:text-[#1C1B18]'
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon
                          className={`w-4 h-4 ${
                            active ? 'text-[#C85A32]' : 'text-[#8C887F]'
                          }`}
                        />
                        {item.label}
                      </span>
                      {item.badge && (
                        <span
                          className={`text-[10.5px] font-mono-code px-1.5 py-0.2 rounded-full ${
                            item.highlightBadge
                              ? 'bg-[#C85A32]/15 text-[#C85A32] font-medium'
                              : darkMode
                              ? 'bg-[#262420] text-[#9E9B93]'
                              : 'bg-[#E2DFD7] text-[#5C5952]'
                          }`}
                        >
                          {item.badge}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* SECTION 2: ACTIVE ML PROJECT PIPELINE */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Project Pipeline
                </span>
                <span className="text-[10.5px] font-mono-code text-[#C85A32] bg-[#C85A32]/10 px-1.5 py-0.2 rounded font-medium">
                  {selectedProject.name}
                </span>
              </div>
              <nav className="space-y-0.5">
                {[
                  { id: 'Workflow', label: 'Workflow DAG', icon: GitBranch, count: '6 nodes' },
                  { id: 'Solution', label: 'Datasets & Schemas', icon: Database, count: `${connectedDatasets.length} tables` },
                  { id: 'Notebook', label: 'Interactive Notebook', icon: Code2, count: '.ipynb' },
                  {
                    id: 'Leakage',
                    label: 'Leakage & Drift',
                    icon: ShieldAlert,
                    count: droppedLeakageCols ? 'Clean' : '2 warn',
                    warn: !droppedLeakageCols
                  },
                  { id: 'Models', label: 'Models & Registry', icon: FlaskConical, count: '3 runs' },
                ].map(item => {
                  const Icon = item.icon;
                  const active = activeSidebarItem === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveSidebarItem(item.id)}
                      className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[13px] transition-all cursor-pointer ${
                        active
                          ? darkMode
                            ? 'bg-[#2D2A25] text-white font-medium'
                            : 'bg-[#E6E3DC] text-[#1C1B18] font-medium'
                          : darkMode
                          ? 'text-[#A6A29A] hover:bg-[#25231F] hover:text-[#EAE6DF]'
                          : 'text-[#57544E] hover:bg-[#EAE7E0]/70 hover:text-[#1C1B18]'
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon
                          className={`w-4 h-4 ${
                            item.warn ? 'text-amber-600 dark:text-amber-400' : 'text-[#8C887F]'
                          }`}
                        />
                        {item.label}
                      </span>
                      {item.count && (
                        <span
                          className={`text-[10.5px] font-mono-code px-1.5 py-0.2 rounded ${
                            item.warn
                              ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300 font-medium'
                              : 'text-[#8C887F]'
                          }`}
                        >
                          {item.count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* SECTION 3: RECENT EXPERIMENT SESSIONS */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[10.5px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Experiment Threads
                </span>
              </div>
              <div className="space-y-0.5">
                {[
                  { title: 'LightGBM EV cost-matrix tuning', tag: 'run_042' },
                  { title: 'Temporal leakage audit (Q3)', tag: 'PSI' },
                  { title: 'UMAP + HDBSCAN RFM clustering', tag: 'Cohort' },
                  { title: 'Out-of-time isotonic calibration', tag: 'Eval' },
                ].map((chat, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setPromptText(`Resume experiment thread: ${chat.title} (${chat.tag})`);
                      triggerToast(`Loaded thread: ${chat.title}`);
                    }}
                    className={`w-full group flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-left text-[12.5px] transition-colors cursor-pointer ${
                      darkMode
                        ? 'text-[#9E9B93] hover:bg-[#25231F] hover:text-[#EAE6DF]'
                        : 'text-[#5C5952] hover:bg-[#EAE7E0]/60 hover:text-[#1C1B18]'
                    }`}
                  >
                    <span className="truncate pr-2">{chat.title}</span>
                    <span className="opacity-75 group-hover:opacity-100 text-[10px] font-mono-code px-1.5 py-0.2 rounded bg-black/5 dark:bg-white/5 text-[#6E6B63] shrink-0">
                      {chat.tag}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          /* ORIGINAL UNPOLISHED SIDEBAR (For Before/After Comparison) */
          <div className="flex-1 overflow-y-auto px-3 space-y-4 py-2 text-[13px] text-[#4A4842]">
            <div>
              <div className="text-[11px] text-[#8C887F] mb-1.5 px-1">Recents</div>
              <div className="space-y-1.5 px-1">
                <div className="truncate">we are bnpl serivce we want i...</div>
                <div className="truncate">I want to find groups of custo...</div>
                <div className="truncate">analyze my data</div>
                <div className="truncate">analyze my data</div>
                <div className="truncate">Build a weekly dashboard of o...</div>
                <div className="flex justify-between items-center">
                  <span>Churn</span>
                  <span className="text-[11px] text-[#8C887F]">project</span>
                </div>
                <div className="truncate">decribe which customer more...</div>
              </div>
            </div>
            <div className="pt-2 border-t border-[#E6E4DD]">
              <div className="text-[11px] text-[#8C887F] mb-1 px-1 flex justify-between">
                <span>Pages</span>
                <span>⌄</span>
              </div>
              <div className="text-[11px] text-[#8C887F] mb-1.5 px-1">Workspace</div>
              <div className="space-y-1">
                <div className="bg-[#E5E4E0] px-2.5 py-1.5 rounded font-medium flex items-center gap-2">
                  <Home className="w-3.5 h-3.5 text-[#C85A32]" /> Home
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2 text-[#57544E]">
                  <Plus className="w-3.5 h-3.5" /> New project
                </div>
                <div className="px-2.5 py-1.5 flex items-center justify-between text-[#57544E]">
                  <span className="flex items-center gap-2">
                    <Bot className="w-3.5 h-3.5" /> Intern
                  </span>
                  <span className="text-[11px]">1</span>
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2 text-[#57544E]">
                  <Cpu className="w-3.5 h-3.5" /> Compute & jobs
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Sidebar Kernel / DuckDB Memory Footer */}
        {isPolished && (
          <div
            className={`px-3.5 py-2.5 border-t flex items-center justify-between text-[11.5px] font-mono-code ${
              darkMode ? 'border-[#2C2A26] text-[#8C887F]' : 'border-[#E6E4DD] text-[#6E6B63]'
            }`}
          >
            <span className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
              DuckDB + Py3.11
            </span>
            <span>VRAM 4.2/16G</span>
          </div>
        )}
      </aside>

      {/* =========================================================
          MAIN WORKSPACE CANVAS
         ========================================================= */}
      <div className="flex-1 flex flex-col h-full relative z-10 overflow-y-auto">
        {/* SLIM TECHNICAL TELEMETRY HEADER BAR (Overview/Projects/Activity Tabs Removed!) */}
        <header
          className={`h-12 px-6 border-b flex items-center justify-between shrink-0 transition-colors ${
            darkMode ? 'border-[#282622] bg-[#161513]/85' : 'border-[#ECEAE3] bg-[#FAF9F6]/85'
          } backdrop-blur-md`}
        >
          {/* Left: Breadcrumbs + Active Git/Experiment Branch */}
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1 text-[#8C887F]">
              <button className="p-1 rounded hover:bg-black/5">
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button className="p-1 rounded hover:bg-black/5">
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>

            <div className="flex items-center gap-2 text-[13px]">
              <span className="text-[#8C887F]">DCLab</span>
              <span className="text-[#C4C0B7]">/</span>
              <span className="text-[#6E6B63]">{selectedProject.name}</span>
              <span className="text-[#C4C0B7]">/</span>
              <span className="font-medium">{activeSidebarItem}</span>
            </div>

            {isPolished && (
              <div
                onClick={() => triggerToast(`Checked out experiment branch: ${selectedProject.branch}`)}
                className={`hidden md:flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] text-[11.5px] font-mono-code border cursor-pointer transition-colors ${
                  darkMode
                    ? 'bg-[#22201D] border-[#302D28] text-[#A6A29A] hover:border-[#C85A32]/50'
                    : 'bg-[#F3F1EC] border-[#E5E2DA] text-[#5C5952] hover:border-[#CFCBC0]'
                }`}
                title="Current Git / MLflow Experiment Branch"
              >
                <GitCommit className="w-3 h-3 text-[#C85A32]" />
                <span>{selectedProject.branch}</span>
              </div>
            )}
          </div>

          {/* Right: Kernel Telemetry + Quick Search + Theme */}
          <div className="flex items-center gap-2.5">
            {isPolished && (
              <button
                onClick={() => {
                  const next =
                    computeTier === '4x A10G • Py3.11'
                      ? 'CPU 32-Core • DuckDB'
                      : '4x A10G • Py3.11';
                  setComputeTier(next);
                  triggerToast(`Switched compute runtime to ${next}`);
                }}
                className={`hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-[7px] text-[11.5px] font-mono-code border transition-colors cursor-pointer ${
                  darkMode
                    ? 'bg-[#22201D] border-[#302D28] text-[#D8D4CC] hover:border-[#423E38]'
                    : 'bg-[#F3F1EC] border-[#E5E2DA] text-[#4A4842] hover:bg-[#EAE7E0]'
                }`}
                title="Click to switch Compute Kernel"
              >
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
                <Cpu className="w-3.5 h-3.5 text-[#C85A32]" />
                <span>{computeTier}</span>
              </button>
            )}

            <button
              onClick={() => setSearchModalOpen(true)}
              className={`flex items-center gap-2.5 px-2.5 py-1 rounded-[7px] text-[12px] border transition-colors cursor-pointer ${
                darkMode
                  ? 'bg-[#22201D] border-[#302D28] text-[#9E9B93] hover:border-[#423E38]'
                  : 'bg-[#F3F1EC] border-[#E5E2DA] text-[#6E6B63] hover:bg-[#EAE7E0]'
              }`}
            >
              <Search className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Search tables, runs...</span>
              <kbd className="text-[10.5px] font-mono-code opacity-75">⌘K</kbd>
            </button>

            <button
              onClick={() => setDarkMode(!darkMode)}
              className="p-1.5 rounded-md text-[#6E6B63] hover:bg-black/5 transition-colors cursor-pointer"
              title="Toggle Dark/Light Mode"
            >
              {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        {/* ORIGINAL FLOATING SUB-NAV (Only shown when viewing "Original (Before)" layout) */}
        {!isPolished && (
          <div className="px-24 pt-4 flex items-center gap-4 text-[13px]">
            <button className="px-2.5 py-1 bg-[#EFECE6] rounded font-medium border-b-2 border-[#1F1E1B]">
              Overview
            </button>
            <button className="text-[#6E6B63] flex items-center gap-1.5">
              Projects <span className="bg-[#E6E3DC] px-1.5 rounded-full text-[11px]">4</span>
            </button>
            <button className="text-[#6E6B63]">Activity</button>
          </div>
        )}

        {/* =========================================================
            MAIN WORKBENCH CONTENT AREA
           ========================================================= */}
        <main className="flex-1 flex flex-col items-center justify-start pt-8 sm:pt-11 px-6 pb-24 max-w-[880px] w-full mx-auto">
          {/* Editorial Hero Heading */}
          <div className="text-center mb-6">
            <h1
              className={`font-serif-editorial text-[36px] sm:text-[42px] leading-[1.12] tracking-[-0.01em] mb-2.5 ${
                darkMode ? 'text-[#F5F2EB]' : 'text-[#181715]'
              }`}
            >
              What are we working on?
            </h1>
            <p
              className={`text-[14px] max-w-[540px] mx-auto leading-relaxed ${
                darkMode ? 'text-[#9E9B93]' : 'text-[#6A6760]'
              }`}
            >
              {isDsPro
                ? 'Frame the modeling objective, pin your validation split & payout matrix, or inspect active runs below.'
                : 'Describe the problem or the question. DCLab asks a few questions, reads your data, then builds it with you.'}
            </p>
          </div>

          {/* =====================================================
              POLISHED DS/MLE COMPOSER vs. ORIGINAL COMPOSER
             ===================================================== */}
          {isPolished ? (
            <div className="w-full space-y-5">
              {/* Unified Composer Card */}
              <div
                className={`w-full rounded-[16px] border transition-all duration-200 ${
                  darkMode
                    ? 'bg-[#1E1C19] border-[#33302B] shadow-[0_12px_36px_-12px_rgba(0,0,0,0.55)] focus-within:border-[#C85A32]/60'
                    : 'bg-white border-[#E4E0D8] shadow-[0_10px_30px_-10px_rgba(28,25,20,0.06)] focus-within:border-[#C85A32]/60 focus-within:shadow-[0_14px_38px_-12px_rgba(200,90,50,0.12)]'
                }`}
              >
                {/* COMPOSER HEADER BAR: Integrated Project Context + Mode Selector */}
                <div
                  className={`px-3.5 py-2.5 border-b flex flex-wrap items-center justify-between gap-2 rounded-t-[16px] ${
                    darkMode
                      ? 'bg-[#181714]/70 border-[#2C2A25]'
                      : 'bg-[#FAF8F5] border-[#EFECE6]'
                  }`}
                >
                  {/* Left: Project Selector Pill */}
                  <div className="relative">
                    <button
                      onClick={() => setProjectDropdownOpen(!projectDropdownOpen)}
                      className={`flex items-center gap-2 px-2.5 py-1 rounded-[7px] text-[12px] font-medium border transition-colors cursor-pointer ${
                        darkMode
                          ? 'bg-[#262420] border-[#36332D] text-[#E6E2DA] hover:border-[#4A463E]'
                          : 'bg-white border-[#E2DFD7] text-[#2B2925] hover:border-[#CFCBC1] shadow-2xs'
                      }`}
                    >
                      <Folder className="w-3.5 h-3.5 text-[#C85A32]" />
                      <span className="text-[#8C887F] font-mono-code text-[10.5px] uppercase">
                        Project
                      </span>
                      <span className="font-semibold">{selectedProject.name}</span>
                      <ChevronDown className="w-3.5 h-3.5 text-[#8C887F]" />
                    </button>

                    {/* Project Switcher Dropdown */}
                    {projectDropdownOpen && (
                      <div
                        className={`absolute left-0 mt-1.5 w-64 rounded-[10px] border p-1.5 shadow-xl z-40 ${
                          darkMode
                            ? 'bg-[#25231F] border-[#38352F] text-[#F2EFE9]'
                            : 'bg-white border-[#E4E0D8] text-[#1F1E1B]'
                        }`}
                      >
                        <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-[#8C887F]">
                          Switch ML Project Context
                        </div>
                        {PROJECTS.map(proj => (
                          <button
                            key={proj.id}
                            onClick={() => {
                              setSelectedProject(proj);
                              setTargetColumn(proj.target);
                              setProjectDropdownOpen(false);
                              triggerToast(`Switched project to ${proj.name} (target: ${proj.target})`);
                            }}
                            className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[6px] text-[12.5px] text-left transition-colors cursor-pointer ${
                              selectedProject.id === proj.id
                                ? 'bg-[#C85A32]/10 text-[#C85A32] font-medium'
                                : darkMode
                                ? 'hover:bg-[#2F2C27]'
                                : 'hover:bg-[#F5F3EE]'
                            }`}
                          >
                            <div>
                              <div>{proj.name}</div>
                              <div className="text-[10.5px] font-mono-code opacity-70">
                                y = {proj.target}
                              </div>
                            </div>
                            <span className="text-[10.5px] font-mono-code opacity-75">
                              {proj.badge}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Right: Mode Segmented Bar */}
                  <div
                    className={`flex items-center p-0.5 rounded-[8px] border overflow-x-auto ${
                      darkMode
                        ? 'bg-[#141311] border-[#2C2A25]'
                        : 'bg-[#F0EDE6] border-[#E4E0D8]'
                    }`}
                  >
                    {MODES.map(m => {
                      const Icon = m.icon;
                      const active = selectedMode === m.id;
                      return (
                        <button
                          key={m.id}
                          onClick={() => setSelectedMode(m.id)}
                          title={m.desc}
                          className={`px-2.5 py-1 rounded-[6px] text-[12px] font-medium flex items-center gap-1.5 transition-all cursor-pointer ${
                            active
                              ? darkMode
                                ? 'bg-[#2C2924] text-[#F5F2EB] shadow-2xs'
                                : 'bg-white text-[#1C1B18] shadow-2xs'
                              : 'text-[#78746C] hover:text-[#2B2925]'
                          }`}
                        >
                          <Icon
                            className={`w-3.2 h-3.2 ${
                              active ? 'text-[#C85A32]' : 'opacity-70'
                            }`}
                          />
                          {m.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* DS/MLE TECHNICAL SPEC PINNING BAR (Target, Validation Split, Metric, Leakage Guard) */}
                {isDsPro && (
                  <div
                    className={`px-3.5 py-2 border-b flex flex-wrap items-center gap-2 text-[11.5px] font-mono-code ${
                      darkMode
                        ? 'bg-[#1B1A17] border-[#292723]'
                        : 'bg-[#FCFBF9] border-[#F2EFE9]'
                    }`}
                  >
                    {/* Target Column Pill */}
                    <button
                      onClick={() => {
                        const next =
                          targetColumn === 'is_churn_30d' ? 'is_churn_90d' : 'is_churn_30d';
                        setTargetColumn(next);
                        triggerToast(`Pinned target variable: ${next}`);
                      }}
                      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] border transition-colors cursor-pointer ${
                        darkMode
                          ? 'bg-[#25231F] border-[#36332D] text-[#E6E2DA] hover:border-[#C85A32]/50'
                          : 'bg-[#F5F3EE] border-[#E5E2DA] text-[#3B3833] hover:border-[#C85A32]/50'
                      }`}
                      title="Click to cycle Target Column (y)"
                    >
                      <Crosshair className="w-3 h-3 text-[#C85A32]" />
                      <span className="text-[#8C887F]">target:</span>
                      <span className="font-semibold">{targetColumn}</span>
                    </button>

                    {/* Cross-Validation Split Strategy */}
                    <button
                      onClick={() => {
                        const next =
                          cvStrategy === 'TimeSeriesSplit (5-fold)'
                            ? 'GroupKFold (customer_id)'
                            : 'TimeSeriesSplit (5-fold)';
                        setCvStrategy(next);
                        triggerToast(`Validation strategy set to ${next}`);
                      }}
                      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] border transition-colors cursor-pointer ${
                        darkMode
                          ? 'bg-[#25231F] border-[#36332D] text-[#E6E2DA] hover:border-[#C85A32]/50'
                          : 'bg-[#F5F3EE] border-[#E5E2DA] text-[#3B3833] hover:border-[#C85A32]/50'
                      }`}
                      title="Click to switch Cross-Validation Strategy"
                    >
                      <Split className="w-3 h-3 text-[#C85A32]" />
                      <span className="text-[#8C887F]">cv:</span>
                      <span>{cvStrategy}</span>
                    </button>

                    {/* Optimization / Business Payout Metric */}
                    <button
                      onClick={() => {
                        const next =
                          evalMetric === 'PR-AUC + EV (€8 / €110)'
                            ? 'Brier Score + Top-10% Lift'
                            : 'PR-AUC + EV (€8 / €110)';
                        setEvalMetric(next);
                        triggerToast(`Optimization objective updated: ${next}`);
                      }}
                      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] border transition-colors cursor-pointer ${
                        darkMode
                          ? 'bg-[#25231F] border-[#36332D] text-[#E6E2DA] hover:border-[#C85A32]/50'
                          : 'bg-[#F5F3EE] border-[#E5E2DA] text-[#3B3833] hover:border-[#C85A32]/50'
                      }`}
                      title="Click to toggle Objective Metric & Cost Matrix"
                    >
                      <Gauge className="w-3 h-3 text-[#C85A32]" />
                      <span className="text-[#8C887F]">metric:</span>
                      <span>{evalMetric}</span>
                    </button>

                    {/* Temporal Leakage Guard Toggle */}
                    <button
                      onClick={() => {
                        setLeakageGuardStrict(!leakageGuardStrict);
                        triggerToast(
                          `Temporal Leakage Guard: ${!leakageGuardStrict ? 'Strict (Active)' : 'Permissive'}`
                        );
                      }}
                      className={`ml-auto inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[6px] border transition-colors cursor-pointer ${
                        leakageGuardStrict
                          ? darkMode
                            ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300'
                            : 'bg-emerald-500/10 border-emerald-600/25 text-emerald-800'
                          : 'bg-amber-500/10 border-amber-500/30 text-amber-700'
                      }`}
                      title="Toggle automatic point-in-time target leakage guard"
                    >
                      <ShieldAlert className="w-3 h-3" />
                      <span>Leakage Guard: {leakageGuardStrict ? 'Strict' : 'Warn'}</span>
                    </button>
                  </div>
                )}

                {/* MAIN PROMPT TEXTAREA */}
                <div className="relative px-4 pt-3.5 pb-2">
                  <textarea
                    ref={textareaRef}
                    rows={3}
                    value={promptText}
                    onChange={e => setPromptText(e.target.value)}
                    className={`w-full resize-none bg-transparent text-[14.5px] leading-relaxed focus:outline-none ${
                      darkMode ? 'text-[#F2EFE9]' : 'text-[#1F1E1B]'
                    }`}
                    placeholder=""
                  />

                  {/* Structured Two-Level Placeholder (Only visible when empty) */}
                  {!promptText && (
                    <div
                      onClick={() => textareaRef.current?.focus()}
                      className="pointer-events-none absolute inset-x-4 top-3.5 space-y-1.5"
                    >
                      <p
                        className={`text-[14.5px] ${
                          darkMode ? 'text-[#8C887F]' : 'text-[#6E6B63]'
                        }`}
                      >
                        Specify your hypothesis, feature engineering logic, or{' '}
                        <span className="font-medium text-[#C85A32]">
                          {selectedMode.toLowerCase()}
                        </span>{' '}
                        objective. Reference tables with{' '}
                        <span className="font-mono-code text-[13px] px-1 py-0.2 rounded bg-black/5 dark:bg-white/10">
                          @table_name
                        </span>
                        .
                      </p>
                      <p
                        className={`text-[13px] italic ${
                          darkMode ? 'text-[#66635B]' : 'text-[#9A968E]'
                        }`}
                      >
                        Example: “Train a Monotonic LightGBM classifier on @customers_q3.parquet;
                        rank active accounts by expected net retention value where a call costs €8
                        and saves €110.”
                      </p>
                    </div>
                  )}
                </div>

                {/* BOTTOM ACTION BAR INSIDE COMPOSER */}
                <div className="px-3.5 pb-3 pt-1.5 flex flex-wrap items-center justify-between gap-2">
                  {/* Left: Interactive Data Source Connector + Schema-Aware Chips */}
                  <div className="flex items-center flex-wrap gap-1.5 relative">
                    <button
                      onClick={() => setDataPopoverOpen(!dataPopoverOpen)}
                      className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-[8px] text-[12px] font-medium border transition-all cursor-pointer ${
                        darkMode
                          ? 'bg-[#262420] border-[#36332D] text-[#D8D4CC] hover:border-[#C85A32]/50'
                          : 'bg-[#FAF8F5] border-[#E2DFD7] text-[#4A4842] hover:bg-[#F2EFE9] hover:border-[#CFCBC1]'
                      }`}
                    >
                      <Database className="w-3.5 h-3.5 text-[#C85A32]" />
                      <span>+ Attach table</span>
                    </button>

                    {/* Connected dataset chips with row & column counts */}
                    {connectedDatasets.map(ds => (
                      <span
                        key={ds.id}
                        onClick={() => setDataPopoverOpen(true)}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[7px] text-[11.5px] font-mono-code border cursor-pointer transition-colors ${
                          darkMode
                            ? 'bg-[#C85A32]/15 border-[#C85A32]/30 text-[#E89574] hover:bg-[#C85A32]/25'
                            : 'bg-[#FDF6F3] border-[#F2D5C9] text-[#A84622] hover:bg-[#FBECE6]'
                        }`}
                        title={`Split: ${ds.split} • Click to inspect schema`}
                      >
                        <FileSpreadsheet className="w-3 h-3 shrink-0" />
                        <span>@{ds.name}</span>
                        <span className="opacity-70 text-[10.5px]">
                          ({ds.rows} · {ds.cols})
                        </span>
                        <button
                          onClick={e => {
                            e.stopPropagation();
                            toggleDataset(ds.id);
                          }}
                          className="hover:opacity-100 opacity-60 ml-0.5"
                          title="Detach table"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      </span>
                    ))}

                    {/* Schema & Data Source Popover */}
                    {dataPopoverOpen && (
                      <div
                        className={`absolute left-0 bottom-10 w-[370px] rounded-[12px] border p-3 shadow-2xl z-40 ${
                          darkMode
                            ? 'bg-[#25231F] border-[#38352F] text-[#F2EFE9]'
                            : 'bg-white border-[#E4E0D8] text-[#1F1E1B]'
                        }`}
                      >
                        <div className="flex items-center justify-between pb-2 mb-2 border-b border-[#ECEAE3] dark:border-[#33302B]">
                          <div>
                            <span className="text-[12px] font-semibold block">
                              Project Data Sources & Schemas
                            </span>
                            <span className="text-[11px] text-[#8C887F]">
                              Click to attach/detach from current experiment context
                            </span>
                          </div>
                          <button
                            onClick={() => setDataPopoverOpen(false)}
                            className="text-[#8C887F] hover:text-[#1F1E1B]"
                          >
                            <X className="w-4 h-4" />
                          </button>
                        </div>
                        <div className="space-y-2">
                          {datasets.map(d => (
                            <div
                              key={d.id}
                              onClick={() => toggleDataset(d.id)}
                              className={`p-2 rounded-[8px] border text-[12px] transition-colors cursor-pointer ${
                                d.connected
                                  ? 'bg-[#C85A32]/10 border-[#C85A32]/30'
                                  : darkMode
                                  ? 'border-[#33302B] hover:bg-[#2F2C27]'
                                  : 'border-[#ECEAE3] hover:bg-[#F5F3EE]'
                              }`}
                            >
                              <div className="flex items-center justify-between mb-1">
                                <span className="font-mono-code font-semibold text-[#C85A32] flex items-center gap-1.5">
                                  <Database className="w-3.5 h-3.5" />
                                  {d.name}
                                </span>
                                <span className="text-[10.5px] font-mono-code text-[#8C887F]">
                                  {d.rows} · {d.cols}
                                </span>
                              </div>
                              <div className="text-[11px] font-mono-code text-[#78746C] truncate">
                                {d.schemaPreview.join(', ')}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Right: Shortcut Hint + Primary CTA */}
                  <div className="flex items-center gap-3">
                    <span className="hidden sm:inline-flex items-center gap-1 text-[11px] font-mono-code text-[#9A968E]">
                      <CornerDownLeft className="w-3 h-3" /> ⌘↵
                    </span>
                    <button
                      onClick={handleDraftSolution}
                      disabled={isSubmitting}
                      className="flex items-center gap-2 px-4 py-2 rounded-[999px] bg-[#C85A32] hover:bg-[#B04B25] active:scale-[0.99] text-white font-medium text-[13.5px] shadow-[0_2px_10px_rgba(200,90,50,0.3)] transition-all cursor-pointer"
                    >
                      <span>
                        {isSubmitting
                          ? 'Compiling DAG...'
                          : isDsPro
                          ? `Run ${selectedMode} Pipeline`
                          : 'Draft the solution'}
                      </span>
                      <ArrowRight className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              </div>

              {/* SINGLE ROW OF DS/MLE STARTER WORKFLOW CHIPS */}
              <div className="flex flex-wrap items-center justify-center gap-2">
                {STARTER_PROMPTS.map(starter => {
                  const Icon = starter.icon;
                  return (
                    <button
                      key={starter.id}
                      onClick={() => handleStarterClick(starter)}
                      className={`group flex items-center gap-2 px-3 py-1.5 rounded-full text-[12px] border transition-all cursor-pointer ${
                        darkMode
                          ? 'bg-[#201E1B]/90 border-[#302D28] text-[#B8B4AC] hover:border-[#C85A32]/50 hover:text-white'
                          : 'bg-[#F5F3EE] border-[#E6E3DC] text-[#57544E] hover:bg-white hover:border-[#D0CCC2] hover:text-[#1C1B18] hover:shadow-2xs'
                      }`}
                    >
                      <Icon className="w-3.5 h-3.5 text-[#C85A32]/80 group-hover:text-[#C85A32] transition-colors" />
                      <span>{starter.label}</span>
                      {isDsPro && (
                        <span
                          className={`text-[10px] font-mono-code px-1.5 py-0.2 rounded ${
                            darkMode
                              ? 'bg-[#2C2924] text-[#9E9B93]'
                              : 'bg-[#EAE7E0] text-[#6E6B63]'
                          }`}
                        >
                          {starter.tag}
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>

              {/* =====================================================
                  DS/MLE ACTIVE PROJECT TELEMETRY & EXPERIMENT LEADERBOARD
                  (Replaces the empty void below the prompt in Pro mode)
                 ===================================================== */}
              {isDsPro && (
                <div className="pt-3 space-y-4 animate-fade-in">
                  {/* 1. DATASET HEALTH & TEMPORAL LEAKAGE DIAGNOSTIC STRIP */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    {/* Card A: Target Distribution & Class Balance */}
                    <div
                      className={`p-3.5 rounded-[12px] border ${
                        darkMode
                          ? 'bg-[#1E1C19]/90 border-[#2F2C27]'
                          : 'bg-white/90 border-[#E6E3DC]'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#8C887F] mb-1">
                        <span>Target Distribution</span>
                        <span className="font-mono-code text-[#C85A32]">Binary (Imbalanced)</span>
                      </div>
                      <div className="flex items-baseline justify-between">
                        <span className="font-mono-code text-[16px] font-semibold">
                          8.4% positive
                        </span>
                        <span className="text-[11.5px] font-mono-code text-[#8C887F]">
                          11,961 / 142,400
                        </span>
                      </div>
                      {/* Visual class balance bar */}
                      <div className="w-full h-1.5 rounded-full bg-[#EAE7E0] dark:bg-[#2C2A25] mt-2 overflow-hidden flex">
                        <div className="bg-[#C85A32] h-full" style={{ width: '8.4%' }} />
                      </div>
                    </div>

                    {/* Card B: Validation Split & Out-of-Time Cutoff */}
                    <div
                      className={`p-3.5 rounded-[12px] border ${
                        darkMode
                          ? 'bg-[#1E1C19]/90 border-[#2F2C27]'
                          : 'bg-white/90 border-[#E6E3DC]'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#8C887F] mb-1">
                        <span>Validation Cutoff</span>
                        <span className="font-mono-code text-emerald-600 dark:text-emerald-400">
                          Point-in-Time OK
                        </span>
                      </div>
                      <div className="font-mono-code text-[14px] font-semibold truncate">
                        OOT Holdout ≥ 2026-08-15
                      </div>
                      <div className="text-[11.5px] text-[#8C887F] mt-1 font-mono-code">
                        Train: 114k · Val: 28.4k (PSI: 0.04)
                      </div>
                    </div>

                    {/* Card C: Automated Target Leakage Alert */}
                    <div
                      className={`p-3.5 rounded-[12px] border transition-colors ${
                        droppedLeakageCols
                          ? darkMode
                            ? 'bg-emerald-950/20 border-emerald-800/40'
                            : 'bg-emerald-50/60 border-emerald-200'
                          : darkMode
                          ? 'bg-amber-950/20 border-amber-700/40'
                          : 'bg-[#FFFBF5] border-[#F3DEC2]'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider mb-1">
                        <span
                          className={`flex items-center gap-1 ${
                            droppedLeakageCols
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-amber-700 dark:text-amber-400'
                          }`}
                        >
                          {droppedLeakageCols ? (
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          ) : (
                            <AlertTriangle className="w-3.5 h-3.5" />
                          )}
                          {droppedLeakageCols ? 'Leakage Resolved' : '2 Leaked Cols Flagged'}
                        </span>
                        {!droppedLeakageCols && (
                          <button
                            onClick={() => {
                              setDroppedLeakageCols(true);
                              triggerToast(
                                'Excluded last_support_call_ts & cancellation_reason from Feature Store'
                              );
                            }}
                            className="text-[10.5px] font-mono-code underline text-[#C85A32] hover:opacity-80 cursor-pointer"
                          >
                            Drop both
                          </button>
                        )}
                      </div>
                      <div className="font-mono-code text-[12px] truncate">
                        {droppedLeakageCols
                          ? '36 clean features verified'
                          : 'last_support_call_ts, cancel_reason'}
                      </div>
                      <div className="text-[11px] text-[#8C887F] mt-1">
                        {droppedLeakageCols
                          ? 'No post-cutoff timestamps detected'
                          : 'Post-event correlation > 0.94 with target'}
                      </div>
                    </div>
                  </div>

                  {/* 2. COMPACT EXPERIMENT LEADERBOARD (Project: Churn) */}
                  <div
                    className={`rounded-[14px] border overflow-hidden ${
                      darkMode
                        ? 'bg-[#1E1C19]/90 border-[#2F2C27]'
                        : 'bg-white border-[#E6E3DC] shadow-2xs'
                    }`}
                  >
                    <div
                      className={`px-4 py-2.5 border-b flex items-center justify-between ${
                        darkMode
                          ? 'bg-[#181714] border-[#2C2A25]'
                          : 'bg-[#FAF8F5] border-[#EFECE6]'
                      }`}
                    >
                      <div className="flex items-center gap-2">
                        <FlaskConical className="w-4 h-4 text-[#C85A32]" />
                        <span className="text-[12.5px] font-semibold">
                          Recent Experiment Leaderboard ({selectedProject.name})
                        </span>
                        <span className="text-[11px] font-mono-code text-[#8C887F]">
                          Sorted by Expected Value (EV @ €8 call / €110 saved)
                        </span>
                      </div>
                      <button
                        onClick={() =>
                          handleStarterClick({
                            mode: 'Report',
                            label: 'Compare top runs',
                            prompt:
                              'Generate an out-of-time calibration and SHAP comparison report across run_042, run_041, and run_039.'
                          })
                        }
                        className="text-[11.5px] font-medium text-[#C85A32] hover:underline flex items-center gap-1 cursor-pointer"
                      >
                        Compare all runs <ArrowRight className="w-3 h-3" />
                      </button>
                    </div>

                    <div className="divide-y divide-[#EFECE6] dark:divide-[#2A2823] text-[12.5px]">
                      {EXPERIMENT_RUNS.map(run => (
                        <div
                          key={run.id}
                          className={`px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 transition-colors ${
                            darkMode ? 'hover:bg-[#25231F]' : 'hover:bg-[#FAF8F5]'
                          }`}
                        >
                          {/* Run ID & Estimator Name */}
                          <div className="flex items-center gap-2.5 min-w-[240px]">
                            <span
                              className={`font-mono-code text-[11px] px-1.5 py-0.5 rounded font-medium ${
                                run.status === 'Best'
                                  ? 'bg-[#C85A32]/15 text-[#C85A32]'
                                  : darkMode
                                  ? 'bg-[#2C2924] text-[#9E9B93]'
                                  : 'bg-[#F0EDE6] text-[#6E6B63]'
                              }`}
                            >
                              {run.id}
                            </span>
                            <div>
                              <div className="font-medium flex items-center gap-1.5">
                                {run.model}
                                {run.status === 'Best' && (
                                  <span className="text-[10px] font-mono-code uppercase px-1.5 py-0.2 rounded bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                                     Champion
                                  </span>
                                )}
                              </div>
                              <div className="text-[11px] font-mono-code text-[#8C887F]">
                                {run.features} · {run.duration}
                              </div>
                            </div>
                          </div>

                          {/* Key ML & Business Metrics */}
                          <div className="flex items-center gap-5 font-mono-code text-[12px]">
                            <div>
                              <span className="text-[#8C887F] text-[10.5px] block">PR-AUC</span>
                              <span className="font-semibold">{run.prAuc}</span>
                            </div>
                            <div>
                              <span className="text-[#8C887F] text-[10.5px] block">
                                Recall@Top10%
                              </span>
                              <span>{run.recallTop10}</span>
                            </div>
                            <div>
                              <span className="text-[#8C887F] text-[10.5px] block">Net EV</span>
                              <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                                {run.expectedValue}
                              </span>
                            </div>
                          </div>

                          {/* Quick DS Actions */}
                          <div className="flex items-center gap-1.5">
                            <button
                              onClick={() => {
                                setSelectedMode('Report');
                                setPromptText(run.promptFork);
                                textareaRef.current?.focus();
                                triggerToast(`Forked ${run.id} into prompt composer`);
                              }}
                              className={`px-2.5 py-1 rounded-[6px] text-[11.5px] font-medium border transition-colors cursor-pointer ${
                                darkMode
                                  ? 'bg-[#262420] border-[#36332D] hover:border-[#C85A32] text-[#E6E2DA]'
                                  : 'bg-white border-[#E2DFD7] hover:border-[#C85A32] text-[#2B2925]'
                              }`}
                            >
                              Fork in Prompt
                            </button>
                            <button
                              onClick={() =>
                                triggerToast(`Opened SHAP & notebook artifact for ${run.id}`)
                              }
                              className={`p-1.5 rounded-[6px] border transition-colors cursor-pointer ${
                                darkMode
                                  ? 'border-[#36332D] text-[#9E9B93] hover:text-white'
                                  : 'border-[#E2DFD7] text-[#6E6B63] hover:text-[#1F1E1B]'
                              }`}
                              title="Open .ipynb Notebook"
                            >
                              <Code2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            /* =====================================================
               ORIGINAL LAYOUT (For Direct Before/After Comparison)
               ===================================================== */
            <div className="w-full">
              {/* Floating awkward top-right buttons */}
              <div className="flex justify-end gap-2 mb-2.5">
                <button className="px-3 py-1.5 bg-white border border-[#E4E0D8] rounded-[8px] text-[12px] flex items-center gap-1.5 shadow-2xs">
                  <Folder className="w-3.5 h-3.5 text-[#6E6B63]" />
                  <span className="text-[#8C887F] uppercase text-[10px]">PROJECT</span>
                  <span className="font-semibold">Churn</span>
                  <ChevronDown className="w-3.5 h-3.5" />
                </button>
                <button className="px-3 py-1.5 bg-white border border-[#E4E0D8] rounded-[8px] text-[12px] font-medium shadow-2xs">
                  + New project
                </button>
              </div>

              {/* Original Prompt Box */}
              <div className="w-full rounded-[16px] bg-white border border-[#E4E0D8] p-4 shadow-sm">
                <textarea
                  rows={3}
                  value={promptText}
                  onChange={e => setPromptText(e.target.value)}
                  placeholder="Describe the problem in one sentence, or ask for any kind of model. For example: rank our clients for next month's call campaign; a call costs about €8 and a subscription is worth about €110."
                  className="w-full resize-none bg-transparent text-[14px] text-[#1F1E1B] placeholder-[#7A766E] focus:outline-none"
                />
                <div className="flex items-center justify-between pt-2">
                  <span className="text-[12.5px] text-[#57544E] flex items-center gap-1.5">
                    <Upload className="w-3.5 h-3.5" /> Connect data
                  </span>
                  <button
                    onClick={handleDraftSolution}
                    className="px-4 py-2 rounded-full bg-[#B85D3B] text-white text-[13px] font-medium flex items-center gap-1.5"
                  >
                    Draft the solution <ArrowRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Competing Double-Row of Pills */}
              <div className="mt-4 space-y-2.5 flex flex-col items-center">
                <div className="flex flex-wrap justify-center gap-2">
                  {MODES.map(m => (
                    <button
                      key={m.id}
                      className="px-4 py-1.5 rounded-full bg-white border border-[#EAE7E0] text-[13px] font-semibold text-[#2B2925] shadow-2xs"
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap justify-center gap-2">
                  {STARTER_PROMPTS.map(s => (
                    <button
                      key={s.id}
                      onClick={() => handleStarterClick(s)}
                      className="px-3.5 py-1.5 rounded-full bg-white border border-[#EAE7E0] text-[12.5px] text-[#57544E] shadow-2xs"
                    >
                      {s.originalLabel}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}
        </main>

        {/* =========================================================
            INTERACTIVE CALLOUT PINS (Explaining each DS/MLE UI upgrade)
           ========================================================= */}
        {showCallouts &&
          CALLOUTS.map(callout => (
            <div key={callout.id} className={`fixed z-30 ${callout.position} hidden lg:block`}>
              <button
                onClick={() =>
                  setActiveCallout(activeCallout?.id === callout.id ? null : callout)
                }
                className={`w-6 h-6 rounded-full flex items-center justify-center text-[11px] font-bold transition-transform cursor-pointer ${
                  activeCallout?.id === callout.id
                    ? 'bg-[#1F1E1B] text-white scale-110 ring-4 ring-[#C85A32]/40'
                    : 'bg-[#C85A32] text-white callout-pulse hover:scale-110'
                }`}
                title={callout.title}
              >
                {callout.id}
              </button>
            </div>
          ))}

        {/* Active Callout Explanation Card */}
        {showCallouts && activeCallout && (
          <div
            className={`fixed bottom-20 right-6 z-40 w-[390px] rounded-[14px] border p-4 shadow-2xl transition-all ${
              darkMode
                ? 'bg-[#24221E] border-[#3A3630] text-[#F2EFE9]'
                : 'bg-white border-[#E2DFD7] text-[#1F1E1B]'
            }`}
          >
            <div className="flex items-start justify-between gap-2 mb-2">
              <span className="text-[13px] font-bold text-[#C85A32]">
                {activeCallout.title}
              </span>
              <button
                onClick={() => setActiveCallout(null)}
                className="text-[#8C887F] hover:text-[#1F1E1B]"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="space-y-2 text-[12.5px]">
              <div className="p-2 rounded-[8px] bg-rose-500/10 border border-rose-500/20">
                <span className="font-semibold text-rose-600 dark:text-rose-400 block text-[11px] uppercase tracking-wider mb-0.5">
                  Before (Original UI)
                </span>
                <p className="opacity-90 leading-snug">{activeCallout.before}</p>
              </div>
              <div className="p-2 rounded-[8px] bg-emerald-500/10 border border-emerald-500/20">
                <span className="font-semibold text-emerald-700 dark:text-emerald-400 block text-[11px] uppercase tracking-wider mb-0.5">
                  After (DS/MLE Upgrade)
                </span>
                <p className="opacity-90 leading-snug">{activeCallout.after}</p>
              </div>
            </div>
          </div>
        )}

        {/* =========================================================
            FLOATING 3-WAY VIEW SWITCHER (DS/MLE Pro | Minimal | Original)
           ========================================================= */}
        <div className="fixed bottom-4 right-6 z-40 flex items-center gap-2">
          <div
            className={`flex items-center gap-1.5 p-1.5 rounded-full border shadow-lg backdrop-blur-md ${
              darkMode
                ? 'bg-[#24221E]/95 border-[#3A3630]'
                : 'bg-white/95 border-[#DFDCD4]'
            }`}
          >
            {/* 3-Way Switcher */}
            <div className="flex items-center bg-[#F2EFE9] dark:bg-[#171614] p-0.5 rounded-full">
              <button
                onClick={() => setViewVersion('dsmle')}
                className={`px-3 py-1 rounded-full text-[12px] font-semibold transition-all cursor-pointer ${
                  viewVersion === 'dsmle'
                    ? 'bg-[#C85A32] text-white shadow-xs'
                    : 'text-[#6E6B63] hover:text-[#1F1E1B]'
                }`}
              >
                🔬 DS/MLE Pro
              </button>
              <button
                onClick={() => setViewVersion('minimal')}
                className={`px-3 py-1 rounded-full text-[12px] font-medium transition-all cursor-pointer ${
                  viewVersion === 'minimal'
                    ? 'bg-[#C85A32] text-white shadow-xs'
                    : 'text-[#6E6B63] hover:text-[#1F1E1B]'
                }`}
              >
                ✨ Clean Minimal
              </button>
              <button
                onClick={() => setViewVersion('original')}
                className={`px-3 py-1 rounded-full text-[12px] font-medium transition-all cursor-pointer ${
                  viewVersion === 'original'
                    ? 'bg-[#1F1E1B] text-white shadow-xs'
                    : 'text-[#6E6B63] hover:text-[#1F1E1B]'
                }`}
              >
                Original (Before)
              </button>
            </div>

            <div className="h-4 w-[1px] bg-[#E2DFD7] dark:bg-[#36332E] mx-0.5" />

            {/* Toggle numbered callout hotspots */}
            <button
              onClick={() => {
                setShowCallouts(!showCallouts);
                if (!showCallouts && !activeCallout) {
                  setActiveCallout(CALLOUTS[2]);
                }
              }}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-[12px] font-medium transition-colors cursor-pointer ${
                showCallouts
                  ? 'bg-[#C85A32]/15 text-[#C85A32]'
                  : 'text-[#6E6B63] hover:bg-black/5'
              }`}
            >
              <Info className="w-3.5 h-3.5" />
              <span>{showCallouts ? 'Hide Notes (6)' : 'Show Notes (6)'}</span>
            </button>
          </div>
        </div>

        {/* Toast Feedback Banner */}
        {toastMessage && (
          <div className="fixed bottom-16 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-full bg-[#1F1E1B] text-white text-[12.5px] font-medium shadow-lg flex items-center gap-2">
            <Sparkles className="w-3.5 h-3.5 text-[#C85A32]" />
            <span>{toastMessage}</span>
          </div>
        )}

        {/* Quick Search (Cmd+K) Modal */}
        {searchModalOpen && (
          <div
            onClick={() => setSearchModalOpen(false)}
            className="fixed inset-0 z-50 bg-black/30 backdrop-blur-xs flex items-start justify-center pt-28 px-4"
          >
            <div
              onClick={e => e.stopPropagation()}
              className={`w-full max-w-lg rounded-[14px] border shadow-2xl overflow-hidden ${
                darkMode
                  ? 'bg-[#22201D] border-[#38352F] text-[#F2EFE9]'
                  : 'bg-white border-[#E4E0D8] text-[#1F1E1B]'
              }`}
            >
              <div className="px-4 py-3 border-b border-[#ECEAE3] dark:border-[#33302B] flex items-center gap-2.5">
                <Search className="w-4 h-4 text-[#C85A32]" />
                <input
                  autoFocus
                  placeholder="Jump to project, dataset, notebook, or command..."
                  className="w-full bg-transparent text-[14px] focus:outline-none"
                />
                <button
                  onClick={() => setSearchModalOpen(false)}
                  className="text-[11px] font-mono-code px-1.5 py-0.5 rounded bg-black/5"
                >
                  ESC
                </button>
              </div>
              <div className="p-2 text-[12.5px] space-y-1">
                <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase text-[#8C887F]">
                  Quick Actions
                </div>
                {STARTER_PROMPTS.slice(0, 3).map(s => (
                  <button
                    key={s.id}
                    onClick={() => {
                      handleStarterClick(s);
                      setSearchModalOpen(false);
                    }}
                    className="w-full flex items-center justify-between px-2.5 py-2 rounded-[8px] hover:bg-[#C85A32]/10 text-left"
                  >
                    <span>{s.label}</span>
                    <span className="text-[11px] font-mono-code text-[#C85A32]">{s.mode}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}