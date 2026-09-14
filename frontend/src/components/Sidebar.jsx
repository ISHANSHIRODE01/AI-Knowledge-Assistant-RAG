import React from 'react';
import { Database, FileText } from 'lucide-react';
import ThemeToggle from './ThemeToggle';

const Sidebar = ({ docs }) => {
    const [searchTerm, setSearchTerm] = React.useState('');

    const filteredDocs = React.useMemo(() => {
        return docs.filter(doc => 
            doc.title.toLowerCase().includes(searchTerm.toLowerCase()) || 
            doc.source.toLowerCase().includes(searchTerm.toLowerCase())
        );
    }, [docs, searchTerm]);

    return (
        <div className="w-80 bg-white dark:bg-gray-800 border-r border-gray-200 dark:border-gray-700 flex flex-col h-full transition-colors">
            {/* Header */}
            <div className="p-6 border-b border-gray-200 dark:border-gray-700 bg-indigo-50 dark:bg-gray-900/50 flex justify-between items-center transition-colors">
                <div>
                    <div className="flex items-center space-x-3 text-indigo-700 dark:text-indigo-400">
                        <Database className="w-6 h-6" />
                        <h1 className="font-bold text-xl tracking-tight text-gray-900 dark:text-gray-100">AI Knowledge</h1>
                    </div>
                    <p className="text-sm text-indigo-600/70 dark:text-indigo-400/70 mt-1 font-medium">Research Assistant</p>
                </div>
                <ThemeToggle />
            </div>

            {/* Search Bar */}
            <div className="px-4 pt-4">
                <div className="relative">
                    <input
                        type="text"
                        placeholder="Search indexed papers..."
                        className="w-full bg-gray-50 dark:bg-gray-900 text-sm py-2 pl-3 pr-10 rounded-lg border border-gray-200 dark:border-gray-700 focus:outline-none focus:ring-2 focus:ring-indigo-500 transition-all dark:text-gray-200"
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                    />
                </div>
            </div>

            {/* Content */}
            <div className="p-4 flex-1 overflow-y-auto">
                <h3 className="text-xs font-bold text-gray-500 dark:text-gray-400 uppercase tracking-wider mb-4 px-2">
                    Indexed Papers ({filteredDocs.length})
                </h3>

                {filteredDocs.length === 0 ? (
                    <div className="text-sm text-gray-500 dark:text-gray-400 italic p-4 text-center bg-gray-50 dark:bg-gray-800/50 rounded-lg">
                        {searchTerm ? "No matching papers found." : "No papers indexed yet."}
                    </div>
                ) : (
                    <div className="space-y-2">
                        {filteredDocs.map((doc, i) => (
                            <div key={i} className="flex items-start p-3 hover:bg-gray-50 dark:hover:bg-gray-700/50 rounded-xl cursor-default transition-all group border border-transparent hover:border-gray-100 dark:hover:border-gray-600">
                                <FileText className="w-5 h-5 text-gray-400 dark:text-gray-500 group-hover:text-indigo-500 dark:group-hover:text-indigo-400 mr-3 flex-shrink-0 mt-0.5 transition-colors" />
                                <div className="min-w-0">
                                    <p className="text-sm text-gray-700 dark:text-gray-200 font-medium truncate" title={doc.title}>
                                        {doc.title}
                                    </p>
                                    <p className="text-xs text-gray-400 dark:text-gray-500 mt-1 truncate" title={doc.source}>
                                        {doc.source}
                                    </p>
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
};

export default Sidebar;
