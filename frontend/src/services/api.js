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

export const streamAPI = async (question, history = [], onChunk, onCitations, onFinal) => {
    try {
        const response = await fetch(`${API_BASE_URL}/stream`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ 
                "question": question, 
                "session_id": "session-123", 
                "history": history 
            })
        });

        if (!response.ok) throw new Error(`Query failed (HTTP ${response.status}).`);
        if (!response.body) throw new Error("ReadableStream not supported in this browser.");

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let done = false;
        let buffer = '';

        while (!done) {
            const { value, done: readerDone } = await reader.read();
            done = readerDone;
            if (value) {
                buffer += decoder.decode(value, { stream: true });
                const events = buffer.split('\n\n');

                // Keep the last partial event in the buffer
                buffer = events.pop();

                for (const evt of events) {
                    const line = evt.trim();
                    if (line.startsWith('data:')) {
                        try {
                            const dataStr = line.replace('data: ', '').trim();
                            if (!dataStr) continue;
                            const parsed = JSON.parse(dataStr);

                            if (parsed.citations && parsed.citations.length > 0) {
                                onCitations(parsed.citations);
                            }
                            if (parsed.chunk) {
                                onChunk(parsed.chunk);
                            }
                            if (parsed.final && onFinal) {
                                onFinal(parsed.final);
                            }
                        } catch (err) {
                            console.error("Failed to parse SSE line", line, err);
                        }
                    }
                }
            }
        }
        
        // Process any final remaining buffer
        if (buffer) {
            const line = buffer.trim();
            if (line.startsWith('data:')) {
                try {
                    const dataStr = line.replace('data: ', '').trim();
                    if (dataStr) {
                        const parsed = JSON.parse(dataStr);
                        if (parsed.citations && parsed.citations.length > 0) {
                            onCitations(parsed.citations);
                        }
                        if (parsed.chunk) {
                            onChunk(parsed.chunk);
                        }
                        if (parsed.final && onFinal) {
                            onFinal(parsed.final);
                        }
                    }
                } catch (err) {
                    console.error("Failed to parse final SSE line", line, err);
                }
            }
        }
    } catch (error) {
        console.error("Stream Fetch Error:", error);
        throw error;
    }
};
