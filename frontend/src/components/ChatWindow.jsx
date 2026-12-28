import React, { useState, useRef, useEffect } from 'react';
import ChatMessage from './ChatMessage';
import InputBox from './InputBox';
import SourcePanel from './SourcePanel';
import { streamAPI } from '../services/api';

const ChatWindow = () => {
    const [messages, setMessages] = useState([
        { role: 'assistant', content: 'Ask me about the indexed research sources. Select an inline citation to see its evidence.' }
    ]);
    const [input, setInput] = useState('');
    const [isLoading, setIsLoading] = useState(false);
    const [isStreaming, setIsStreaming] = useState(false);
    const messagesEndRef = useRef(null);

    const scrollToBottom = () => {
        messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    };

    useEffect(() => {
        scrollToBottom();
    }, [messages]);

    const handleSend = async (e) => {
        e.preventDefault();
        if (!input.trim() || isStreaming) return;

        const userMsg = input;
        setInput('');
        const responseIndex = messages.length + 1;
        setMessages(prev => [...prev, { role: 'user', content: userMsg },
            { role: 'assistant', content: '', citations: [] }]);
        setIsLoading(true);
        setIsStreaming(true);

        const historyForAPI = messages.slice(-4).map(({ role, content }) => ({ role, content }));
        const updateResponse = (update) => {
            setMessages(prev => prev.map((message, index) =>
                index === responseIndex ? { ...message, ...update(message) } : message
            ));
        };

        try {
            await streamAPI(
                userMsg,
                historyForAPI,
                ({ chunk, citations }) => {
                    setIsLoading(false);
                    updateResponse(message => ({
                        content: message.content + chunk,
                        citations: [...new Map([...message.citations, ...citations]
                            .map(citation => [citation.id, citation])).values()],
                    }));
                },
                ({ final, citations }) => updateResponse(() => ({ content: final, citations }))
            );
        } catch (error) {
            updateResponse(() => ({ content: error.message, citations: [] }));
        } finally {
            setIsLoading(false);
            setIsStreaming(false);
        }
    };

    const latestCitations = [...messages].reverse().find(message => message.role === 'assistant')?.citations || [];

    return (
        <div className="flex h-full bg-white dark:bg-gray-900 overflow-hidden transition-colors rounded-xl shadow-xl border border-gray-200 dark:border-gray-700">
            {/* Center Panel (Chat + Input Box) */}
            <div className="flex flex-col flex-1 min-w-0 relative">
                {/* Header */}
                <div className="bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700 px-6 py-4 flex items-center justify-between shadow-xs z-10 transition-colors">
                    <div>
                        <h2 className="text-lg font-bold text-gray-800 dark:text-gray-100 tracking-tight">AI Research Engine</h2>
                        <div className="flex items-center space-x-2 mt-1.5">
                            <span className="relative flex h-2 w-2">
                                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                            </span>
                            <p className="inline text-[11px] font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-widest">
                                Connected to FAISS Backend
                            </p>
                        </div>
                    </div>
                </div>

                {/* Chat Area */}
                <div className="flex-1 overflow-y-auto p-4 md:p-6 bg-gray-50/50 dark:bg-gray-900/50">
                    <div className="max-w-4xl mx-auto space-y-1">
                        {messages.map((msg, idx) => (
                            <ChatMessage key={idx} message={msg} />
                        ))}
                        {isLoading && (
                            <div className="flex items-center space-x-2 text-indigo-400 dark:text-indigo-500 p-4">
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce"></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                                <div className="w-2.5 h-2.5 bg-indigo-500 rounded-full animate-bounce" style={{ animationDelay: '0.4s' }}></div>
                            </div>
                        )}
                        <div ref={messagesEndRef} className="h-4" />
                    </div>
                </div>

                <InputBox 
                    input={input} 
                    setInput={setInput} 
                    handleSend={handleSend} 
                    isLoading={isLoading} 
                    isStreaming={isStreaming} 
                />
            </div>

            {/* Right Panel (Sources) */}
            <div className="hidden lg:flex h-full border-l border-gray-200 dark:border-gray-700 bg-white dark:bg-gray-800 transition-colors relative">
                <SourcePanel citations={latestCitations} />
            </div>
        </div>
    );
};

export default ChatWindow;
