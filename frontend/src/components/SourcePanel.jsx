import React from 'react';
import { BookOpen, AlertCircle } from 'lucide-react';

const SourcePanel = ({ citations }) => {
    return (
        <div className="w-72 lg:w-80 bg-white dark:bg-gray-800 border-l border-gray-200 dark:border-gray-700 flex flex-col h-full transition-colors flex-shrink-0">
            <div className="p-5 border-b border-gray-200 dark:border-gray-700 bg-gray-50/50 dark:bg-gray-900/50 transition-colors">
                <h2 className="text-sm font-bold text-gray-800 dark:text-gray-100 flex items-center tracking-wide uppercase">
                    <BookOpen className="w-4 h-4 mr-2 text-indigo-500" />
                    Sources
                </h2>
                <p className="text-xs text-gray-400 dark:text-gray-500 mt-1">Context from latest query</p>
            </div>
            
            <div className="flex-1 overflow-y-auto p-4 bg-gray-50 dark:bg-gray-900/20 transition-colors">
                {!citations || citations.length === 0 ? (
                    <div className="flex flex-col items-center justify-center p-6 text-center text-gray-400 dark:text-gray-500 mt-10 space-y-3">
                        <AlertCircle className="w-8 h-8 opacity-30" />
                        <p className="text-sm italic text-gray-500 dark:text-gray-400">
                            No sources retrieved yet.<br/>Ask a question to see references.
                        </p>
                    </div>
                ) : (
                    <div className="space-y-4">
                        {citations.map((cit, idx) => (
                            <div key={idx} className="bg-white dark:bg-gray-800 p-4 rounded-xl border border-gray-200 dark:border-gray-700 shadow-sm hover:shadow-md transition-all group">
                                <h4 className="text-sm font-bold text-gray-800 dark:text-gray-100 leading-snug break-words">
                                    {cit.title || "Unknown Document"}
                                </h4>
                                <div className="mt-2 text-xs font-mono bg-gray-100 dark:bg-gray-900 px-2 py-1.5 rounded text-gray-500 dark:text-gray-400 truncate border border-gray-200 dark:border-gray-800" title={cit.source}>
                                    {cit.source}
                                </div>
                                {cit.snippet ? (
                                    <div className="mt-3">
                                        <p className="text-[10px] font-bold text-indigo-500 uppercase tracking-widest mb-1">Evidence</p>
                                        <p className="text-xs text-gray-600 dark:text-gray-300 leading-relaxed italic border-l-2 border-indigo-200 dark:border-indigo-500/50 pl-3">
                                            "{cit.snippet}"
                                        </p>
                                    </div>
                                ) : (
                                    <p className="mt-3 text-xs text-gray-400 dark:text-gray-500 italic">No evidence found.</p>
                                )}
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
};

export default SourcePanel;
