import React, { useEffect, useState, useCallback } from 'react';
import Head from 'next/head';

/* ─── Training Stats Component ─── */
function TrainingStatsBar({ stats }: { stats: any }) {
    if (!stats) return null;
    return (
        <div className="training-bar">
            <div className="training-bar-title">⚡ Training Progress</div>
            <div className="training-stats-grid">
                <div className="training-stat">
                    <div className="training-stat-value">{stats.total_games ?? '—'}</div>
                    <div className="training-stat-label">Games Played</div>
                </div>
                <div className="training-stat">
                    <div className="training-stat-value">{stats.total_examples ?? '—'}</div>
                    <div className="training-stat-label">Training Examples</div>
                </div>
                <div className="training-stat">
                    <div className="training-stat-value">
                        {stats.training_iterations ?? '—'}
                    </div>
                    <div className="training-stat-label">Iterations</div>
                </div>
                <div className="training-stat">
                    <div className="training-stat-value">
                        {typeof stats.latest_loss === 'number' ? stats.latest_loss.toFixed(4) : '—'}
                    </div>
                    <div className="training-stat-label">Latest Loss</div>
                </div>
                <div className="training-stat">
                    <div className="training-stat-value">
                        {stats.hours_trained ?? 0}h
                    </div>
                    <div className="training-stat-label">Hours Trained</div>
                </div>
                <div className="training-stat">
                    <div className="training-stat-value">
                        {typeof stats.estimated_elo === 'number' && stats.estimated_elo > 0
                            ? <span className="elo-badge">♔ {Math.round(stats.estimated_elo)}</span>
                            : '—'}
                    </div>
                    <div className="training-stat-label">Est. Elo</div>
                </div>
            </div>
        </div>
    );
}

/* ─── Main Dashboard ─── */
export default function HUD() {
    const [trainingStats, setTrainingStats] = useState<any>(null);

    const fetchStats = useCallback(async () => {
        try {
            const res = await fetch(`http://${window.location.hostname}:8000/stats`);
            if (res.ok) {
                const data = await res.json();
                setTrainingStats(data);
            }
        } catch {
            // Bridge not available yet, ignore
        }
    }, []);

    useEffect(() => {
        // Poll training stats every 5 seconds for a more responsive UI
        fetchStats();
        const interval = setInterval(fetchStats, 5000);

        return () => clearInterval(interval);
    }, [fetchStats]);

    return (
        <>
            <Head>
                <title>AlphaZero Training Dashboard</title>
                <meta name="description" content="AlphaZero chess self-play training statistics" />
            </Head>

            <div className="dashboard">
                <header className="dashboard-header">
                    <h1 className="dashboard-title">AlphaZero Training Dashboard</h1>
                </header>

                <TrainingStatsBar stats={trainingStats} />
                
                {!trainingStats && (
                    <div className="loading-container">
                        <div className="loading-dots">
                            <div className="loading-dot" />
                            <div className="loading-dot" />
                            <div className="loading-dot" />
                        </div>
                        <div className="loading-text">Connecting to ML Server...</div>
                    </div>
                )}
            </div>
        </>
    );
}
