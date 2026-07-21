import { HttpClient } from '@angular/common/http';
import { Injectable } from '@angular/core';
import { Observable } from 'rxjs';
import { CompareResponse, GenerateRequest, NetworkGraph } from './network.types';

const API_BASE = 'http://127.0.0.1:8000';

@Injectable({ providedIn: 'root' })
export class NetworkService {
  constructor(private http: HttpClient) {}

  generate(request: GenerateRequest = {}): Observable<NetworkGraph> {
    return this.http.post<NetworkGraph>(`${API_BASE}/network/generate`, request);
  }

  compare(network: NetworkGraph): Observable<CompareResponse> {
    return this.http.post<CompareResponse>(`${API_BASE}/network/compare`, network);
  }
}
