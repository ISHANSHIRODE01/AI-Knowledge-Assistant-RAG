import React from 'react';
import { Send, StopCircle } from 'lucide-react';

const InputBox = ({ input, setInput, handleSend, isLoading, isStreaming }) => {
    return (
        <div className="bg-white dark:bg-gray-800 border-t border-gray-200 dark:border-gray-700 p-4 md:p-6 transition-colors shadow-[0_-5px_15px_rgba(0,0,0,0.02)] dark:shadow-[0_-5px_15px_rgba(0,0,0,0.2)] z-10 relative mt-auto flex-shrink-0">
            <form onSubmit={handleSend} className="relative flex items-center max-w-4xl mx-auto">
                <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    placeholder="Ask a question about the papers..."
                    className="w-full bg-gray-50 dark:bg-gray-900 border border-gray-300 dark:border-gray-600 rounded-full px-6 py-4 pr-16 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 dark:focus:ring-indigo-500/50 focus:border-indigo-500 dark:focus:border-indigo-400 text-gray-800 dark:text-gray-100 shadow-sm transition-all text-sm md:text-base placeholder-gray-400 dark:placeholder-gray-500"
                    disabled={isStreaming && !isLoading}
                    autoFocus
                />
                <button
                    type="submit"
                    disabled={(!input.trim() && !isStreaming)}
                    className={`absolute right-2 p-3 rounded-full transition-all ${isStreaming
                            ? 'bg-red-50 dark:bg-red-500/10 text-red-500 dark:text-red-400 hover:bg-red-100 dark:hover:bg-red-500/20 cursor-not-allowed'
                            : 'bg-indigo-600 dark:bg-indigo-500 hover:bg-indigo-700 dark:hover:bg-indigo-600 text-white shadow-md hover:shadow-lg disabled:bg-gray-300 dark:disabled:bg-gray-700 disabled:text-gray-500 dark:disabled:text-gray-500 disabled:shadow-none'
                        } disabled:opacity-50 flex items-center justify-center`}
                >
                    {isStreaming ? <StopCircle className="w-5 h-5" /> : <Send className="w-5 h-5 ml-1" />}
                </button>
            </form>
            <div className="text-center mt-3 text-xs text-gray-400 dark:text-gray-500 font-medium">
                AI Knowledge Assistant may produce inaccurate information about research papers. Please verify citations.
            </div>
        </div>
    );
};

export default InputBox;
