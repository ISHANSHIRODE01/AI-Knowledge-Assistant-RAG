import React from 'react';

const CitationCard = ({ citation }) => (
    <div className="mt-2 space-y-2 text-sm">
        <p className="font-semibold">{citation.title}</p>
        {citation.evidence_type && <p className="text-xs capitalize">{citation.evidence_type}</p>}
        {citation.page && <p className="text-xs">Page {citation.page}</p>}
        <blockquote className="whitespace-pre-wrap border-l-2 border-indigo-500 pl-3">
            {citation.snippet}
        </blockquote>
        {citation.url && (
            <a className="text-indigo-600 dark:text-indigo-300 underline"
                href={citation.url} target="_blank" rel="noreferrer">
                Open paper
            </a>
        )}
    </div>
);

export default CitationCard;
