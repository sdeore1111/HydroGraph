import { Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';

@Component({
  selector: 'app-summary-panel',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './summary-panel.component.html',
  styleUrl: './summary-panel.component.css',
})
export class SummaryPanelComponent {
  @Input() totalNodes = 0;
  @Input() naiveOverflowCount = 0;
  @Input() gnnOverflowCount = 0;
}
