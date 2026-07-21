export interface NetworkNode {
  id: number;
  x: number;
  y: number;
  elevation: number;
  depth: number;
  capacity: number;
  base_inflow?: number;
  flow_rate?: number;
  overflow?: number;
}

export interface NetworkEdge {
  source: number;
  target: number;
  length: number;
  slope: number;
  roughness: number;
  flow_rate?: number;
  pressure_loss?: number;
}

export interface NetworkGraph {
  nodes: NetworkNode[];
  edges: NetworkEdge[];
}

export interface GenerateRequest {
  min_nodes?: number;
  max_nodes?: number;
  mode?: 'normal' | 'stressed';
}

export interface NodeComparison {
  id: number;
  capacity: number;
  naive_flow_rate: number;
  naive_overflow: boolean;
  gnn_flow_rate: number;
  gnn_overflow: boolean;
}

export interface CompareResponse {
  nodes: NodeComparison[];
  naive_overflow_count: number;
  gnn_overflow_count: number;
}

export type NodeStatus = 'normal' | 'naive-only' | 'gnn-only' | 'both';
