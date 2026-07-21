import { CommonModule } from '@angular/common';
import { Component, signal } from '@angular/core';
import { NetworkGraphComponent } from './network-graph/network-graph.component';
import { SummaryPanelComponent } from './summary-panel/summary-panel.component';
import { NetworkService } from './network.service';
import { CompareResponse, NetworkGraph } from './network.types';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, NetworkGraphComponent, SummaryPanelComponent],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent {
  title = 'HydroGraph';

  network = signal<NetworkGraph | null>(null);
  comparison = signal<CompareResponse | null>(null);
  loading = signal(false);
  error = signal<string | null>(null);

  constructor(private networkService: NetworkService) {}

  generateNetwork(): void {
    this.loading.set(true);
    this.error.set(null);

    this.networkService.generate({ min_nodes: 10, max_nodes: 18, mode: 'stressed' }).subscribe({
      next: (net) => {
        this.network.set(net);
        this.networkService.compare(net).subscribe({
          next: (cmp) => {
            this.comparison.set(cmp);
            this.loading.set(false);
          },
          error: (err) => this.handleError(err),
        });
      },
      error: (err) => this.handleError(err),
    });
  }

  private handleError(err: unknown): void {
    console.error(err);
    this.error.set('Failed to reach the backend. Is it running at http://127.0.0.1:8000?');
    this.loading.set(false);
  }
}
