import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || '/api/v1';

export const queryAPI = async (question, history = []) => {
    const response = await axios.post(`${API_BASE_URL}/query`, {
        question,
        session_id: "session-123",
        history: history
    });
    return response.data;
};

export const fetchDocuments = async () => {
    const response = await axios.get(`${API_BASE_URL}/documents`);
    return response.data;
};

export const streamAPI = async (question, history, onChunk, onFinal) => {
    const response = await fetch(`${API_BASE_URL}/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history }),
    });
    if (!response.ok || !response.body) throw new Error(`Query failed (HTTP ${response.status}).`);

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    try {
        while (true) {
            const { value, done } = await reader.read();
            if (done) throw new Error('The connection closed before the answer finished.');
            buffer += decoder.decode(value, { stream: true });
            const events = buffer.split('\n\n');
            buffer = events.pop();
            for (const event of events) {
                if (!event.startsWith('data:')) continue;
                const payload = JSON.parse(event.slice(5).trim());
                if (payload.error) throw new Error(payload.error);
                if (payload.is_final) {
                    onFinal(payload);
                    return;
                }
                if (payload.chunk) onChunk(payload);
            }
        }
    } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
    }
};
