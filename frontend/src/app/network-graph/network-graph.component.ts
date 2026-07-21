import { Component, Input, computed, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { NetworkGraph, NodeComparison, NodeStatus } from '../network.types';

interface PlotNode {
  id: number;
  cx: number;
  cy: number;
  status: NodeStatus;
}

interface PlotEdge {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

const VIEW_SIZE = 600;
const PADDING = 40;

const STATUS_COLORS: Record<NodeStatus, string> = {
  normal: '#3aa757',
  'naive-only': '#f2a900',
  'gnn-only': '#7b5ee0',
  both: '#d1453b',
};

@Component({
  selector: 'app-network-graph',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './network-graph.component.html',
  styleUrl: './network-graph.component.css',
})
export class NetworkGraphComponent {
  private networkSignal = signal<NetworkGraph | null>(null);
  private comparisonNodesSignal = signal<NodeComparison[]>([]);

  readonly viewSize = VIEW_SIZE;
  readonly statusColors = STATUS_COLORS;

  @Input() set network(value: NetworkGraph | null) {
    this.networkSignal.set(value);
  }

  @Input() set comparisonNodes(value: NodeComparison[] | null) {
    this.comparisonNodesSignal.set(value ?? []);
  }

  private statusById = computed<Map<number, NodeStatus>>(() => {
    const map = new Map<number, NodeStatus>();
    for (const c of this.comparisonNodesSignal()) {
      map.set(c.id, this.deriveStatus(c));
    }
    return map;
  });

  private scale = computed(() => {
    const net = this.networkSignal();
    if (!net || net.nodes.length === 0) {
      return { minX: 0, minY: 0, spanX: 1, spanY: 1 };
    }
    const xs = net.nodes.map((n) => n.x);
    const ys = net.nodes.map((n) => n.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    return {
      minX,
      minY,
      spanX: maxX - minX || 1,
      spanY: maxY - minY || 1,
    };
  });

  plotNodes = computed<PlotNode[]>(() => {
    const net = this.networkSignal();
    if (!net) return [];
    const { minX, minY, spanX, spanY } = this.scale();
    const drawable = VIEW_SIZE - 2 * PADDING;

    return net.nodes.map((n) => ({
      id: n.id,
      cx: PADDING + ((n.x - minX) / spanX) * drawable,
      cy: PADDING + ((n.y - minY) / spanY) * drawable,
      status: this.statusById().get(n.id) ?? 'normal',
    }));
  });

  plotEdges = computed<PlotEdge[]>(() => {
    const net = this.networkSignal();
    if (!net) return [];
    const { minX, minY, spanX, spanY } = this.scale();
    const drawable = VIEW_SIZE - 2 * PADDING;
    const byId = new Map(net.nodes.map((n) => [n.id, n]));

    return net.edges
      .map((e) => {
        const source = byId.get(e.source);
        const target = byId.get(e.target);
        if (!source || !target) return null;
        return {
          x1: PADDING + ((source.x - minX) / spanX) * drawable,
          y1: PADDING + ((source.y - minY) / spanY) * drawable,
          x2: PADDING + ((target.x - minX) / spanX) * drawable,
          y2: PADDING + ((target.y - minY) / spanY) * drawable,
        };
      })
      .filter((e): e is PlotEdge => e !== null);
  });

  private deriveStatus(c: NodeComparison): NodeStatus {
    if (c.naive_overflow && c.gnn_overflow) return 'both';
    if (c.naive_overflow) return 'naive-only';
    if (c.gnn_overflow) return 'gnn-only';
    return 'normal';
  }

  colorFor(status: NodeStatus): string {
    return STATUS_COLORS[status];
  }
}
