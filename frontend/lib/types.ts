// API contract: the JSON shapes the Python backend sends (backend/app/api/routes.py, backend/app/agent/runtime.py).
// If you change a field on the backend, change it here too.

export type SentimentLabel = 'negative' | 'neutral' | 'positive';

export const BEHAVIOUR_MODES = ['normal', 'concerned', 'frustrated', 'angry', 'human_takeover'] as const;
export type BehaviourMode = (typeof BEHAVIOUR_MODES)[number];

export type MessageRole = 'user' | 'assistant' | 'system' | 'tool';

export interface SentimentScores {
  negative: number;
  neutral: number;
  positive: number;
}

/** Raw output of the local sentiment classifier. */
export interface SentimentResult {
  label: SentimentLabel;
  scores: SentimentScores;
  confidence: number;
  latencyMs: number;
  /** `onnx` when the local model ran, `fallback` when the lexicon fallback was used. */
  source: 'onnx' | 'fallback';
  error?: string;
}

/** Output of the frustration detection engine. */
export interface FrustrationAnalysis {
  sentiment: SentimentLabel;
  confidence: number;
  frustration_score: number;
  urgency_score: number;
  message_frustration: number;
  message_urgency: number;
  repeated_issue: boolean;
  escalation_intent: boolean;
  human_requested: boolean;
  resolution_signal: boolean;
  confusion: boolean;
  recommended_mode: BehaviourMode;
  /** Emotion model probabilities (0-1) per signal, and the ones above their threshold. */
  emotions?: Record<string, number>;
  detected_emotions?: string[];
  signals: string[];
}

/** Output of the local emotion model (fine-tuned multilingual-e5-small). */
export interface EmotionResult {
  scores: Record<string, number>;
  detected: string[];
  latencyMs: number;
  source: 'onnx' | 'unavailable';
  error?: string;
}

export type ResponseStyle = 'conversational' | 'focused' | 'concise' | 'minimal' | 'handover';
export type EmpathyLevel = 'normal' | 'elevated' | 'high' | 'very_high';

/** Policy produced by the Behaviour Controller and handed to the LLM. */
export interface BehaviourPolicy {
  mode: BehaviourMode;
  response_style: ResponseStyle;
  empathy_level: EmpathyLevel;
  ask_questions: boolean;
  repeat_previous_steps: boolean;
  prioritize_resolution: boolean;
  allow_autonomous_tools: boolean;
  offer_human_support: boolean;
  human_takeover: boolean;
  max_response_words: number | null;
  max_tool_steps: number;
  guidance: string[];
}

export interface BehaviourThresholds {
  concerned: number;
  frustrated: number;
  angry: number;
  takeover: number;
  hysteresis: number;
  min_messages_in_mode: number;
}

export interface FailedAction {
  signature: string;
  tool: string;
  input: unknown;
  error: string;
  count: number;
  last_failed_at: string;
}

export type PendingActionStatus = 'pending' | 'approved' | 'rejected' | 'cancelled' | 'executed' | 'failed';

export interface PendingAction {
  id: string;
  tool: string;
  input: unknown;
  reason: string;
  status: PendingActionStatus;
  message_id: string | null;
  created_at: string;
  resolved_at?: string;
}

export interface UnresolvedIssue {
  description: string;
  first_seen_at: string;
}

export interface ConversationState {
  conversation_id: string;
  frustration_score: number;
  urgency_score: number;
  current_mode: BehaviourMode;
  messages_in_mode: number;
  unresolved_issues: UnresolvedIssue[];
  previously_provided_info: Record<string, string>;
  failed_actions: FailedAction[];
  pending_actions: PendingAction[];
  current_task: string | null;
  human_takeover: boolean;
  handover_summary: string | null;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  metadata: MessageMetadata;
  client_message_id?: string | null;
  created_at: string;
}

export interface MessageMetadata {
  status?: 'streaming' | 'complete' | 'error' | 'interrupted';
  tool_calls?: ToolCallSummary[];
  sources?: string[];
  model?: string;
  usage?: LlmUsage;
  mode?: BehaviourMode;
  approval?: { action_id: string; tool: string; reason: string; status: PendingActionStatus } | null;
  kind?: 'handover' | 'approval_result' | 'notice';
  error?: string;
  [key: string]: unknown;
}

export interface ToolCallSummary {
  execution_id: string;
  tool: string;
  status: ToolExecutionStatus;
  duration_ms?: number;
  summary?: string | null;
}

export type ToolExecutionStatus = 'running' | 'success' | 'error' | 'timeout' | 'blocked' | 'approval_required' | 'cached';

export interface ToolExecutionRecord {
  id: string;
  conversation_id: string;
  message_id: string | null;
  tool_name: string;
  input: unknown;
  output: unknown;
  status: ToolExecutionStatus;
  execution_duration_ms: number | null;
  error: string | null;
  created_at: string;
}

export interface LlmUsage {
  input_tokens: number;
  output_tokens: number;
  thinking_tokens: number;
  cached_tokens: number;
}

export interface LlmMetrics {
  provider: string;
  model: string;
  usage: LlmUsage;
  /** null when no price is configured for the model. */
  estimated_cost_usd: number | null;
  time_to_first_token_ms: number | null;
  total_duration_ms: number;
  llm_calls: number;
  tool_calls: number;
}

export interface SentimentEventRecord {
  id: string;
  conversation_id: string;
  message_id: string;
  sentiment: SentimentLabel;
  frustration_score: number;
  urgency_score: number;
  confidence: number;
  escalation_intent: boolean;
  human_requested: boolean;
  details: Partial<FrustrationAnalysis> & { classifier?: SentimentResult; emotion_model?: EmotionResult };
  created_at: string;
}

export interface BehaviourEventRecord {
  id: string;
  conversation_id: string;
  previous_mode: BehaviourMode;
  new_mode: BehaviourMode;
  reason: string;
  policy: BehaviourPolicy;
  created_at: string;
}

export type ThinkingLevel = 'minimal' | 'low' | 'medium' | 'high';

export interface ModelPrice {
  input: number;
  output: number;
  cached?: number;
}

export interface ToolConfiguration {
  firecrawl: { enabled: boolean; timeout_ms: number };
  hyperbrowser: { enabled: boolean; timeout_ms: number };
  max_tool_steps: number;
}

export interface AgentSettings {
  id: string;
  llm_provider: 'gemini';
  llm_model: string;
  memory_model: string;
  thinking_level: ThinkingLevel;
  sentiment_model: string;
  behaviour_thresholds: BehaviourThresholds;
  tool_configuration: ToolConfiguration;
  model_pricing: Record<string, ModelPrice>;
  updated_at: string;
}

export interface Conversation {
  id: string;
  title: string;
  status: 'active' | 'human_takeover';
  summary: string | null;
  summarized_until: string | null;
  created_at: string;
  updated_at: string;
}

// ---- Runtime events (SSE). Every dashboard value is derived from these.

export type AgentStatus = 'idle' | 'analyzing' | 'planning' | 'tool' | 'generating' | 'handover' | 'error';

export type AgentEventType =
  | 'message.created'
  | 'message.delta'
  | 'message.updated'
  | 'sentiment.analyzed'
  | 'behaviour.changed'
  | 'behaviour.policy'
  | 'state.updated'
  | 'agent.status'
  | 'tool.started'
  | 'tool.progress'
  | 'tool.finished'
  | 'llm.started'
  | 'llm.metrics'
  | 'approval.requested'
  | 'approval.resolved'
  | 'memory.updated'
  | 'conversation.cleared'
  | 'settings.updated'
  | 'error';

export interface AgentEvent<T = any> {
  id: string;
  type: AgentEventType;
  /** Present on events that belong in the execution timeline. */
  label?: string;
  level?: 'info' | 'warn' | 'error';
  data: T;
  duration_ms?: number;
  at: string;
}
