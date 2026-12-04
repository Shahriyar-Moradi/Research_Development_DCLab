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
  SlidersHorizontal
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
  { id: 'churn', name: 'Churn', badge: 'Active', datasets: 2, models: 3 },
  { id: 'bnpl', name: 'BNPL Credit Scoring', badge: 'v2.1', datasets: 4, models: 5 },
  { id: 'ltv', name: 'Q4 LTV Forecast', badge: 'Draft', datasets: 1, models: 1 },
  { id: 'pricing', name: 'Dynamic Pricing Engine', badge: 'Prod', datasets: 3, models: 4 },
];

const MODES = [
  { id: 'Model', label: 'Model', icon: BarChart3, desc: 'Train, evaluate & deploy predictive models' },
  { id: 'Plan', label: 'Plan', icon: Compass, desc: 'Scope business problem & ROI framework' },
  { id: 'Report', label: 'Report', icon: FileText, desc: 'Generate executive findings & charts' },
  { id: 'Analyze', label: 'Analyze', icon: PieChart, desc: 'Deep-dive exploratory data analysis' },
  { id: 'Prepare', label: 'Prepare', icon: SlidersHorizontal, desc: 'Clean, join & engineer features' },
  { id: 'Learn', label: 'Learn', icon: GraduationCap, desc: 'Understand methodology & leakage risks' },
];

const STARTER_PROMPTS = [
  {
    id: 'churn',
    label: 'Predict customer churn',
    originalLabel: 'Predict churn',
    mode: 'Model',
    icon: Sparkles,
    dataset: 'customers_q3.parquet',
    prompt: 'Rank our active subscribers by 30-day churn probability for next month’s retention call campaign; a call costs €8 and a saved subscription is worth €110.'
  },
  {
    id: 'sales',
    label: 'Analyze my sales',
    originalLabel: 'Analyse my sales', // Fixed UK/US inconsistency in polished version
    mode: 'Analyze',
    icon: PieChart,
    dataset: 'orders_2026_ytd.csv',
    prompt: 'Break down Q3 revenue drivers across regions and product tiers, highlighting cohorts with unusual margin compression.'
  },
  {
    id: 'segments',
    label: 'Find customer segments',
    originalLabel: 'Find customer segments',
    mode: 'Analyze',
    icon: Users,
    dataset: 'user_behavior_logs.parquet',
    prompt: 'Cluster our customer base by purchasing cadence, average order value, and support ticket frequency to identify high-LTV personas.'
  },
  {
    id: 'clean',
    label: 'Clean or combine files',
    originalLabel: 'Clean or combine files',
    mode: 'Prepare',
    icon: Wand2,
    dataset: 'crm_export_raw.csv',
    prompt: 'Deduplicate customer records across CRM and Stripe exports, normalize currency fields to EUR, and flag timestamps with target leakage.'
  },
  {
    id: 'dashboard',
    label: 'Build weekly dashboard',
    originalLabel: 'Weekly dashboard',
    mode: 'Report',
    icon: LayoutDashboard,
    dataset: 'kpi_warehouse_view',
    prompt: 'Build an automated weekly executive dashboard tracking net revenue retention, cohort churn, and campaign ROI.'
  }
];

const SAMPLE_DATASETS = [
  { id: 'd1', name: 'customers_q3.parquet', rows: '42.8k rows', size: '14.2 MB', connected: true },
  { id: 'd2', name: 'stripe_subscriptions.csv', rows: '118.4k rows', size: '38.1 MB', connected: false },
  { id: 'd3', name: 'call_campaign_history.json', rows: '9.1k rows', size: '2.4 MB', connected: false },
];

const CALLOUTS = [
  {
    id: 1,
    title: '1. Inverted Sidebar Hierarchy',
    before: 'Ephemeral chat history ("Recents") sat at the very top with typos ("we are bnpl serivce...") and duplicate "analyze my data" items, pushing core Workspace & Project tools below the fold.',
    after: 'Core Workspace navigation & Active Project tools sit at the top. Recents are tucked neatly at the bottom with auto-summarized, clean titles.',
    position: 'top-[155px] left-[225px]'
  },
  {
    id: 2,
    title: '2. Aligned Top Bar & Segmented Tabs',
    before: '"Overview | Projects 4 | Activity" floated on an arbitrary grid line below the header that matched neither the breadcrumb nor the centered prompt box.',
    after: 'View switcher tabs are anchored directly inside the top navigation bar, creating a unified horizontal rhythm and saving vertical space.',
    position: 'top-[12px] left-[490px]'
  },
  {
    id: 3,
    title: '3. Integrated Project Context & Mode Bar',
    before: '"PROJECT Churn" and "+ New project" floated awkwardly above the right edge of the prompt box, and "+ New project" duplicated the sidebar button.',
    after: 'Project context is docked cleanly into the top bar of the composer card alongside a sleek Mode selector, eliminating floating clutter.',
    position: 'top-[290px] left-[330px]'
  },
  {
    id: 4,
    title: '4. Eliminated the "Wall of Buttons"',
    before: 'Two stacked rows of nearly identical white pills ("Model | Plan..." over "Predict churn | Analyse my sales...") competed for visual hierarchy.',
    after: 'Functional Modes live inside the prompt header, leaving a single, scannable row of icon-badged Starter Templates below.',
    position: 'top-[290px] right-[260px]'
  },
  {
    id: 5,
    title: '5. Interactive Data Attachment & Structured Prompt',
    before: '"Connect data" looked like plain static text, and the two-sentence placeholder blended instruction with the example.',
    after: 'Interactive "+ Connect data" pill with live dataset badges, structured two-tier placeholder typography, and a keyboard shortcut hint (⌘↵).',
    position: 'top-[455px] left-[380px]'
  },
  {
    id: 6,
    title: '6. Consistent Locale & Starter Chips',
    before: 'Mixed US ("Analyze") and UK ("Analyse my sales") spelling right next to each other, with no visual distinction between modes and starter prompts.',
    after: 'Unified US English spelling, subtle category icons, and one-click prompt population.',
    position: 'top-[540px] left-[520px]'
  }
];

export default function App() {
  // UI Comparison States
  const [viewVersion, setViewVersion] = useState('polished'); // 'polished' | 'original'
  const [showCallouts, setShowCallouts] = useState(true);
  const [activeCallout, setActiveCallout] = useState(null);
  const [darkMode, setDarkMode] = useState(false);

  // Interactive Workspace States
  const [activeTopTab, setActiveTopTab] = useState('Overview');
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

  const textareaRef = useRef(null);

  const triggerToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => setToastMessage(null), 3200);
  };

  const handleStarterClick = (starter) => {
    setSelectedMode(starter.mode);
    setPromptText(starter.prompt);
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
    triggerToast(`Loaded "${starter.label}" template in ${starter.mode} mode`);
  };

  const toggleDataset = (id) => {
    setDatasets(prev =>
      prev.map(d => (d.id === id ? { ...d, connected: !d.connected } : d))
    );
  };

  const connectedDatasets = datasets.filter(d => d.connected);

  const handleDraftSolution = () => {
    if (!promptText.trim()) {
      triggerToast('Tip: Click one of the starter templates below or type a question first!');
      return;
    }
    setIsSubmitting(true);
    setTimeout(() => {
      setIsSubmitting(false);
      triggerToast(`DCLab initialized ${selectedMode} workflow for project "${selectedProject.name}"`);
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

  const isPolished = viewVersion === 'polished';

  return (
    <div
      className={`font-sans-ui h-screen w-full overflow-hidden flex select-none relative transition-colors duration-300 ${
        darkMode
          ? 'bg-[#171614] text-[#F2EFE9]'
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
              'radial-gradient(circle at 62% 28%, rgba(200, 90, 50, 0.055) 0%, rgba(217, 145, 95, 0.025) 38%, transparent 70%)'
          }}
        />
      )}

      {/* =========================================================
          LEFT SIDEBAR (Polished vs. Original Comparison)
         ========================================================= */}
      <aside
        className={`w-[248px] shrink-0 h-full flex flex-col border-r z-20 transition-colors ${
          darkMode
            ? 'bg-[#1E1D1A] border-[#2C2A26]'
            : 'bg-[#F3F1EC] border-[#E6E4DD]'
        }`}
      >
        {/* Brand Header */}
        <div className="h-13 px-3.5 pt-3 pb-2 flex items-center justify-between">
          <div className="flex items-center gap-2.5 cursor-pointer group">
            <div className="w-6 h-6 rounded-[6px] bg-[#C85A32] flex items-center justify-center text-white font-bold text-[11px] tracking-tight shadow-xs group-hover:bg-[#B04B25] transition-colors">
              DC
            </div>
            <span className="font-serif-editorial font-medium text-[19px] tracking-tight">
              DCLab
            </span>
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

        {/* Primary New Chat Action */}
        <div className="px-3 py-2">
          {isPolished ? (
            <button
              onClick={() => {
                setPromptText('');
                triggerToast('Started a fresh analysis session');
              }}
              className={`w-full flex items-center justify-between px-3 py-2 rounded-[8px] text-[13px] font-medium border transition-all shadow-2xs ${
                darkMode
                  ? 'bg-[#262420] border-[#36332E] hover:bg-[#2F2D28] text-[#F2EFE9]'
                  : 'bg-[#FAF9F5] border-[#E2DFD7] hover:border-[#D0CCC0] hover:bg-white text-[#2B2925]'
              }`}
            >
              <span className="flex items-center gap-2">
                <span className="w-4 h-4 rounded-full bg-[#C85A32]/15 text-[#C85A32] flex items-center justify-center">
                  <Plus className="w-3 h-3 stroke-[2.5]" />
                </span>
                New analysis
              </span>
              <kbd className={`text-[10px] font-mono-code px-1.5 py-0.5 rounded ${
                darkMode ? 'bg-[#1A1917] text-[#8C887F]' : 'bg-[#F0EDE6] text-[#7A766E]'
              }`}>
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

        {/* SIDEBAR BODY: Polished (Workspace -> Project -> Recents) vs Original (Recents at top) */}
        {isPolished ? (
          <div className="flex-1 overflow-y-auto px-2.5 space-y-5 py-2">
            {/* SECTION 1: WORKSPACE (Elevated to Top) */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Workspace
                </span>
              </div>
              <nav className="space-y-0.5">
                {[
                  { id: 'Home', label: 'Home', icon: Home },
                  { id: 'Projects', label: 'Projects', icon: FolderKanban, badge: '4' },
                  { id: 'Intern', label: 'AI Intern', icon: Bot, badge: '1 active', highlightBadge: true },
                  { id: 'Compute', label: 'Compute & jobs', icon: Cpu },
                ].map(item => {
                  const Icon = item.icon;
                  const active = activeSidebarItem === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveSidebarItem(item.id)}
                      className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[13px] transition-all ${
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
                          className={`text-[11px] px-1.5 py-0.2 rounded-full font-medium ${
                            item.highlightBadge
                              ? 'bg-[#C85A32]/15 text-[#C85A32]'
                              : darkMode
                              ? 'bg-[#2C2A26] text-[#9E9B93]'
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

            {/* SECTION 2: ACTIVE PROJECT CONTEXT */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Active Project
                </span>
                <span className="text-[11px] font-mono-code text-[#C85A32] bg-[#C85A32]/10 px-1.5 py-0.2 rounded">
                  {selectedProject.name}
                </span>
              </div>
              <nav className="space-y-0.5">
                {[
                  { id: 'Workflow', label: 'Workflow', icon: GitBranch },
                  { id: 'Solution', label: 'Solution & data', icon: Database, count: '2' },
                  { id: 'Notebook', label: 'Notebook', icon: BookOpen },
                  { id: 'Leakage', label: 'Leakage & features', icon: ShieldAlert },
                  { id: 'Models', label: 'Models', icon: BarChart3, count: '3' },
                ].map(item => {
                  const Icon = item.icon;
                  const active = activeSidebarItem === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveSidebarItem(item.id)}
                      className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[13px] transition-all ${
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
                        <Icon className="w-4 h-4 text-[#8C887F]" />
                        {item.label}
                      </span>
                      {item.count && (
                        <span className="text-[11px] font-mono-code text-[#8C887F]">
                          {item.count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* SECTION 3: CLEANED & SUMMARIZED RECENTS (At bottom) */}
            <div>
              <div className="px-2.5 pb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[#8C887F]">
                  Recent Sessions
                </span>
              </div>
              <div className="space-y-0.5">
                {[
                  { title: 'BNPL customer segmentation', tag: 'BNPL' },
                  { title: 'High-value customer clusters', tag: 'Churn' },
                  { title: 'Q3 sales exploratory analysis', tag: 'LTV' },
                  { title: 'Weekly executive KPI dashboard', tag: 'Report' },
                  { title: 'Churn risk factor breakdown', tag: 'Churn' },
                ].map((chat, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setPromptText(`Resume analysis: ${chat.title}`);
                      triggerToast(`Opened session: ${chat.title}`);
                    }}
                    className={`w-full group flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-left text-[12.5px] transition-colors ${
                      darkMode
                        ? 'text-[#9E9B93] hover:bg-[#25231F] hover:text-[#EAE6DF]'
                        : 'text-[#5C5952] hover:bg-[#EAE7E0]/60 hover:text-[#1C1B18]'
                    }`}
                  >
                    <span className="truncate pr-2">{chat.title}</span>
                    <span className="opacity-0 group-hover:opacity-100 text-[10px] font-mono-code px-1.5 py-0.2 rounded bg-[#DCD9D0]/70 text-[#57544E] transition-opacity shrink-0">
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

            <div>
              <div className="text-[11px] text-[#8C887F] mb-1.5 px-1">Project · Churn</div>
              <div className="space-y-1 text-[#57544E]">
                <div className="px-2.5 py-1.5 flex items-center gap-2">
                  <GitBranch className="w-3.5 h-3.5" /> Workflow
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2">
                  <Database className="w-3.5 h-3.5" /> Solution & data
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2">
                  <BookOpen className="w-3.5 h-3.5" /> Notebook
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2">
                  <ShieldAlert className="w-3.5 h-3.5" /> Leakage & features
                </div>
                <div className="px-2.5 py-1.5 flex items-center gap-2">
                  <BarChart3 className="w-3.5 h-3.5" /> Models
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Sidebar Footer Status */}
        {isPolished && (
          <div
            className={`px-3.5 py-2.5 border-t flex items-center justify-between text-[12px] ${
              darkMode ? 'border-[#2C2A26] text-[#8C887F]' : 'border-[#E6E4DD] text-[#6E6B63]'
            }`}
          >
            <span className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              Engine Ready
            </span>
            <span className="font-mono-code text-[11px]">v2.4</span>
          </div>
        )}
      </aside>

      {/* =========================================================
          MAIN WORKSPACE CANVAS
         ========================================================= */}
      <div className="flex-1 flex flex-col h-full relative z-10 overflow-y-auto">
        {/* TOP HEADER BAR */}
        <header
          className={`h-13 px-6 border-b flex items-center justify-between shrink-0 transition-colors ${
            darkMode ? 'border-[#282622] bg-[#171614]/80' : 'border-[#ECEAE3] bg-[#FAF9F6]/80'
          } backdrop-blur-md`}
        >
          {/* Left: History Controls + Breadcrumbs + Integrated View Tabs (in Polished mode) */}
          <div className="flex items-center gap-4">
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
              <span className="font-medium">{activeSidebarItem}</span>
            </div>

            {/* POLISHED FIX #2: View tabs aligned cleanly inside the header bar */}
            {isPolished && (
              <>
                <div className={`h-4 w-[1px] mx-1 ${darkMode ? 'bg-[#2C2A26]' : 'bg-[#E2DFD7]'}`} />
                <div
                  className={`flex items-center p-0.5 rounded-[8px] border ${
                    darkMode
                      ? 'bg-[#22201D] border-[#2E2C27]'
                      : 'bg-[#F1EFE9] border-[#E5E2DA]'
                  }`}
                >
                  {[
                    { id: 'Overview', label: 'Overview' },
                    { id: 'Projects', label: 'Projects', count: 4 },
                    { id: 'Activity', label: 'Activity' },
                  ].map(tab => {
                    const active = activeTopTab === tab.id;
                    return (
                      <button
                        key={tab.id}
                        onClick={() => setActiveTopTab(tab.id)}
                        className={`px-3 py-1 rounded-[6px] text-[12.5px] font-medium flex items-center gap-1.5 transition-all ${
                          active
                            ? darkMode
                              ? 'bg-[#302D28] text-white shadow-2xs'
                              : 'bg-white text-[#1C1B18] shadow-2xs'
                            : 'text-[#78746C] hover:text-[#1C1B18]'
                        }`}
                      >
                        {tab.label}
                        {tab.count && (
                          <span
                            className={`text-[10.5px] px-1.5 py-0.2 rounded-full ${
                              active
                                ? 'bg-[#C85A32]/15 text-[#C85A32]'
                                : 'bg-black/5 text-[#78746C]'
                            }`}
                          >
                            {tab.count}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </>
            )}
          </div>

          {/* Right: Search Pill + Utility Icons */}
          <div className="flex items-center gap-2">
            {isPolished ? (
              <button
                onClick={() => setSearchModalOpen(true)}
                className={`flex items-center gap-3 px-2.5 py-1 rounded-[7px] text-[12.5px] border transition-colors ${
                  darkMode
                    ? 'bg-[#22201D] border-[#302D28] text-[#9E9B93] hover:border-[#423E38]'
                    : 'bg-[#F3F1EC] border-[#E5E2DA] text-[#6E6B63] hover:bg-[#EAE7E0]'
                }`}
              >
                <Search className="w-3.5 h-3.5" />
                <span>Quick search...</span>
                <kbd className="text-[10.5px] font-mono-code opacity-75">⌘K</kbd>
              </button>
            ) : (
              <button
                onClick={() => setSearchModalOpen(true)}
                className="flex items-center gap-1.5 text-[12px] text-[#6E6B63] px-2 py-1"
              >
                <Search className="w-3.5 h-3.5" />
                <span>⌘K</span>
              </button>
            )}

            <button
              onClick={() => triggerToast('Workspace split-pane view toggled')}
              className="p-1.5 rounded-md text-[#6E6B63] hover:bg-black/5 transition-colors"
              title="Toggle Split View"
            >
              <Layers className="w-4 h-4" />
            </button>
            <button
              onClick={() => triggerToast('Workspace settings opened')}
              className="p-1.5 rounded-md text-[#6E6B63] hover:bg-black/5 transition-colors"
              title="Settings"
            >
              <Settings className="w-4 h-4" />
            </button>
            <button
              onClick={() => setDarkMode(!darkMode)}
              className="p-1.5 rounded-md text-[#6E6B63] hover:bg-black/5 transition-colors"
              title="Toggle Theme"
            >
              {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </header>

        {/* ORIGINAL FLOATING SUB-NAV (Only shown when viewing "Original" layout) */}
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
            CENTER HERO & COMPOSER AREA
           ========================================================= */}
        <main className="flex-1 flex flex-col items-center justify-center px-6 pb-20 max-w-[780px] w-full mx-auto">
          {activeTopTab === 'Overview' ? (
            <>
              {/* Hero Heading */}
              <div className="text-center mb-7">
                <h1
                  className={`font-serif-editorial text-[40px] sm:text-[44px] leading-[1.15] tracking-[-0.01em] mb-3 ${
                    darkMode ? 'text-[#F5F2EB]' : 'text-[#181715]'
                  }`}
                >
                  What are we working on?
                </h1>
                <p
                  className={`text-[14.5px] max-w-[500px] mx-auto leading-relaxed ${
                    darkMode ? 'text-[#9E9B93]' : 'text-[#6A6760]'
                  }`}
                >
                  Describe the problem or the question. DCLab asks a few questions, reads your data,
                  then builds it with you.
                </p>
              </div>

              {/* =====================================================
                  POLISHED COMPOSER vs. ORIGINAL COMPOSER
                 ===================================================== */}
              {isPolished ? (
                <div className="w-full">
                  {/* Unified Composer Card */}
                  <div
                    className={`w-full rounded-[16px] border transition-all duration-200 ${
                      darkMode
                        ? 'bg-[#201E1B] border-[#33302B] shadow-[0_12px_36px_-12px_rgba(0,0,0,0.5)] focus-within:border-[#C85A32]/60'
                        : 'bg-white border-[#E4E0D8] shadow-[0_10px_30px_-10px_rgba(28,25,20,0.06)] focus-within:border-[#C85A32]/60 focus-within:shadow-[0_14px_38px_-12px_rgba(200,90,50,0.12)]'
                    }`}
                  >
                    {/* COMPOSER HEADER BAR: Integrated Project Context + Mode Selector */}
                    <div
                      className={`px-3.5 py-2.5 border-b flex flex-wrap items-center justify-between gap-2 rounded-t-[16px] ${
                        darkMode
                          ? 'bg-[#1B1917]/60 border-[#2C2A25]'
                          : 'bg-[#FAF8F5] border-[#EFECE6]'
                      }`}
                    >
                      {/* Left: Project Selector Pill */}
                      <div className="relative">
                        <button
                          onClick={() => setProjectDropdownOpen(!projectDropdownOpen)}
                          className={`flex items-center gap-2 px-2.5 py-1 rounded-[7px] text-[12px] font-medium border transition-colors ${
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
                            className={`absolute left-0 mt-1.5 w-60 rounded-[10px] border p-1.5 shadow-xl z-40 ${
                              darkMode
                                ? 'bg-[#25231F] border-[#38352F] text-[#F2EFE9]'
                                : 'bg-white border-[#E4E0D8] text-[#1F1E1B]'
                            }`}
                          >
                            <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-[#8C887F]">
                              Switch Project Context
                            </div>
                            {PROJECTS.map(proj => (
                              <button
                                key={proj.id}
                                onClick={() => {
                                  setSelectedProject(proj);
                                  setProjectDropdownOpen(false);
                                  triggerToast(`Switched project context to ${proj.name}`);
                                }}
                                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[6px] text-[12.5px] text-left transition-colors ${
                                  selectedProject.id === proj.id
                                    ? 'bg-[#C85A32]/10 text-[#C85A32] font-medium'
                                    : darkMode
                                    ? 'hover:bg-[#2F2C27]'
                                    : 'hover:bg-[#F5F3EE]'
                                }`}
                              >
                                <span>{proj.name}</span>
                                <span className="text-[10.5px] font-mono-code opacity-75">
                                  {proj.badge}
                                </span>
                              </button>
                            ))}
                            <div className="my-1 border-t border-[#EAE7E0] dark:border-[#33302B]" />
                            <button
                              onClick={() => {
                                setProjectDropdownOpen(false);
                                triggerToast('New project modal triggered');
                              }}
                              className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-[6px] text-[12.5px] text-[#C85A32] hover:bg-[#C85A32]/10 font-medium"
                            >
                              <Plus className="w-3.5 h-3.5" />
                              Create new project
                            </button>
                          </div>
                        )}
                      </div>

                      {/* Right: Integrated Mode Segmented Bar (Replaces the competing middle row of pills) */}
                      <div
                        className={`flex items-center p-0.5 rounded-[8px] border ${
                          darkMode
                            ? 'bg-[#161513] border-[#2C2A25]'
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
                              className={`px-2.5 py-1 rounded-[6px] text-[12px] font-medium flex items-center gap-1.5 transition-all ${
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

                      {/* Structured 2-level Placeholder (Only visible when empty) */}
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
                            Describe the business problem in one sentence, or ask for a specific{' '}
                            <span className="font-medium text-[#C85A32]">{selectedMode.toLowerCase()}</span>{' '}
                            workflow.
                          </p>
                          <p
                            className={`text-[13px] italic ${
                              darkMode ? 'text-[#66635B]' : 'text-[#9A968E]'
                            }`}
                          >
                            Example: “Rank our clients for next month’s retention call campaign; a call
                            costs €8 and a saved subscription is worth €110.”
                          </p>
                        </div>
                      )}
                    </div>

                    {/* BOTTOM ACTION BAR INSIDE COMPOSER */}
                    <div className="px-3.5 pb-3 pt-1.5 flex flex-wrap items-center justify-between gap-2">
                      {/* Left: Interactive Data Source Connector + Attached Dataset Chips */}
                      <div className="flex items-center flex-wrap gap-2 relative">
                        <button
                          onClick={() => setDataPopoverOpen(!dataPopoverOpen)}
                          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-[8px] text-[12.5px] font-medium border transition-all ${
                            darkMode
                              ? 'bg-[#262420] border-[#36332D] text-[#D8D4CC] hover:border-[#C85A32]/50'
                              : 'bg-[#FAF8F5] border-[#E2DFD7] text-[#4A4842] hover:bg-[#F2EFE9] hover:border-[#CFCBC1]'
                          }`}
                        >
                          <Upload className="w-3.5 h-3.5 text-[#C85A32]" />
                          <span>Connect data</span>
                        </button>

                        {/* Connected dataset chips */}
                        {connectedDatasets.map(ds => (
                          <span
                            key={ds.id}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-[7px] text-[11.5px] font-mono-code border ${
                              darkMode
                                ? 'bg-[#C85A32]/15 border-[#C85A32]/30 text-[#E89574]'
                                : 'bg-[#FDF6F3] border-[#F2D5C9] text-[#A84622]'
                            }`}
                          >
                            <FileSpreadsheet className="w-3 h-3" />
                            {ds.name}
                            <span className="opacity-65">({ds.rows})</span>
                            <button
                              onClick={() => toggleDataset(ds.id)}
                              className="hover:opacity-100 opacity-60 ml-0.5"
                              title="Detach dataset"
                            >
                              <X className="w-3 h-3" />
                            </button>
                          </span>
                        ))}

                        {/* Data Source Selector Popover */}
                        {dataPopoverOpen && (
                          <div
                            className={`absolute left-0 bottom-10 w-80 rounded-[12px] border p-2.5 shadow-xl z-40 ${
                              darkMode
                                ? 'bg-[#25231F] border-[#38352F] text-[#F2EFE9]'
                                : 'bg-white border-[#E4E0D8] text-[#1F1E1B]'
                            }`}
                          >
                            <div className="flex items-center justify-between pb-2 mb-2 border-b border-[#ECEAE3] dark:border-[#33302B]">
                              <span className="text-[12px] font-semibold">
                                Project Datasets ({selectedProject.name})
                              </span>
                              <button
                                onClick={() => setDataPopoverOpen(false)}
                                className="text-[#8C887F] hover:text-[#1F1E1B]"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            </div>
                            <div className="space-y-1">
                              {datasets.map(d => (
                                <button
                                  key={d.id}
                                  onClick={() => toggleDataset(d.id)}
                                  className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[7px] text-[12px] transition-colors ${
                                    d.connected
                                      ? 'bg-[#C85A32]/10 text-[#C85A32]'
                                      : darkMode
                                      ? 'hover:bg-[#2F2C27]'
                                      : 'hover:bg-[#F5F3EE]'
                                  }`}
                                >
                                  <div className="flex items-center gap-2 truncate">
                                    <Database className="w-3.5 h-3.5 shrink-0" />
                                    <span className="font-mono-code truncate">{d.name}</span>
                                  </div>
                                  <div className="flex items-center gap-2 shrink-0">
                                    <span className="text-[10.5px] text-[#8C887F]">{d.rows}</span>
                                    {d.connected && <Check className="w-3.5 h-3.5 text-[#C85A32]" />}
                                  </div>
                                </button>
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
                          <span>{isSubmitting ? 'Drafting solution...' : 'Draft the solution'}</span>
                          <ArrowRight className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* SINGLE ROW OF STARTER TEMPLATES (Cleanly differentiated from Modes) */}
                  <div className="mt-4 flex flex-col items-center">
                    <div className="flex flex-wrap items-center justify-center gap-2">
                      {STARTER_PROMPTS.map(starter => {
                        const Icon = starter.icon;
                        return (
                          <button
                            key={starter.id}
                            onClick={() => handleStarterClick(starter)}
                            className={`group flex items-center gap-2 px-3 py-1.5 rounded-full text-[12.5px] border transition-all cursor-pointer ${
                              darkMode
                                ? 'bg-[#201E1B]/90 border-[#302D28] text-[#B8B4AC] hover:border-[#C85A32]/50 hover:text-white'
                                : 'bg-[#F6F4EE] border-[#E6E3DC] text-[#57544E] hover:bg-white hover:border-[#D0CCC2] hover:text-[#1C1B18] hover:shadow-2xs'
                            }`}
                          >
                            <Icon className="w-3.5 h-3.5 text-[#C85A32]/80 group-hover:text-[#C85A32] transition-colors" />
                            <span>{starter.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              ) : (
                /* =====================================================
                   ORIGINAL LAYOUT (For Direct Visual Comparison)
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
            </>
          ) : (
            /* Secondary Tab Preview (Projects or Activity) */
            <div
              className={`w-full rounded-[14px] border p-6 ${
                darkMode ? 'bg-[#201E1B] border-[#33302B]' : 'bg-white border-[#E4E0D8]'
              }`}
            >
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h2 className="font-serif-editorial text-2xl">
                    {activeTopTab === 'Projects' ? 'Active Workspace Projects (4)' : 'Recent Pipeline Activity'}
                  </h2>
                  <p className="text-[13px] text-[#8C887F]">
                    Switch back to the "Overview" tab in the top bar to view the main prompt composer.
                  </p>
                </div>
                <button
                  onClick={() => setActiveTopTab('Overview')}
                  className="px-3 py-1.5 rounded-lg bg-[#C85A32] text-white text-[12.5px] font-medium"
                >
                  Back to Overview
                </button>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {PROJECTS.map(p => (
                  <div
                    key={p.id}
                    onClick={() => {
                      setSelectedProject(p);
                      setActiveTopTab('Overview');
                    }}
                    className={`p-3.5 rounded-[10px] border cursor-pointer transition-all ${
                      darkMode
                        ? 'border-[#33302B] hover:border-[#C85A32]'
                        : 'border-[#EAE7E0] hover:border-[#C85A32] bg-[#FAF9F6]'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-semibold text-[14px]">{p.name}</span>
                      <span className="text-[11px] font-mono-code px-2 py-0.5 rounded bg-[#C85A32]/10 text-[#C85A32]">
                        {p.badge}
                      </span>
                    </div>
                    <div className="text-[12px] text-[#8C887F]">
                      {p.datasets} connected datasets · {p.models} trained models
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </main>

        {/* =========================================================
            INTERACTIVE CALLOUT PINS (Explaining each UI improvement)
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
            className={`fixed bottom-20 right-6 z-40 w-[380px] rounded-[14px] border p-4 shadow-2xl transition-all ${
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
                  Before (Original Issue)
                </span>
                <p className="opacity-90 leading-snug">{activeCallout.before}</p>
              </div>
              <div className="p-2 rounded-[8px] bg-emerald-500/10 border border-emerald-500/20">
                <span className="font-semibold text-emerald-700 dark:text-emerald-400 block text-[11px] uppercase tracking-wider mb-0.5">
                  After (Polished Fix)
                </span>
                <p className="opacity-90 leading-snug">{activeCallout.after}</p>
              </div>
            </div>
          </div>
        )}

        {/* =========================================================
            FLOATING COMPARISON & CALLOUT CONTROL BAR (Bottom Center/Right)
           ========================================================= */}
        <div className="fixed bottom-4 right-6 z-40 flex items-center gap-2">
          <div
            className={`flex items-center gap-1.5 p-1.5 rounded-full border shadow-lg backdrop-blur-md ${
              darkMode
                ? 'bg-[#24221E]/95 border-[#3A3630]'
                : 'bg-white/95 border-[#DFDCD4]'
            }`}
          >
            {/* Before / After Switcher */}
            <div className="flex items-center bg-[#F2EFE9] dark:bg-[#171614] p-0.5 rounded-full">
              <button
                onClick={() => setViewVersion('polished')}
                className={`px-3 py-1 rounded-full text-[12px] font-semibold transition-all cursor-pointer ${
                  isPolished
                    ? 'bg-[#C85A32] text-white shadow-xs'
                    : 'text-[#6E6B63] hover:text-[#1F1E1B]'
                }`}
              >
                ✨ Polished UI
              </button>
              <button
                onClick={() => setViewVersion('original')}
                className={`px-3 py-1 rounded-full text-[12px] font-medium transition-all cursor-pointer ${
                  !isPolished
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
              <span>{showCallouts ? 'Hide Hotspots (6)' : 'Show Hotspots (6)'}</span>
            </button>
          </div>
        </div>

        {/* Toast Feedback Banner */}
        {toastMessage && (
          <div className="fixed bottom-16 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-full bg-[#1F1E1B] text-white text-[12.5px] font-medium shadow-lg flex items-center gap-2 animate-fade-in">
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