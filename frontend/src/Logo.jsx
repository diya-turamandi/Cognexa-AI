import { useId } from "react";

function Logo({ compact = false, subtitle = false, className = "", onClick, href }) {
  const gradientId = `cognexa-mark-${useId().replace(/:/g, "")}`;
  const contents = (
    <>
      <svg className="cognexa-logo-mark" viewBox="0 0 48 48" aria-hidden="true">
        <defs>
          <linearGradient id={gradientId} x1="7" y1="5" x2="42" y2="43" gradientUnits="userSpaceOnUse">
            <stop stopColor="#9B72FF" />
            <stop offset=".55" stopColor="#6D5BFF" />
            <stop offset="1" stopColor="#37D8E9" />
          </linearGradient>
        </defs>
        <path className="logo-mark-frame" stroke={`url(#${gradientId})`} d="M24 3.75 41.5 13.9v20.2L24 44.25 6.5 34.1V13.9L24 3.75Z" />
        <path className="logo-mark-links" stroke={`url(#${gradientId})`} d="m15.1 17.4 8.6 6.5m9.2-8.1-9.2 8.1m.3 1 7.3 7.6m-15.4-1.6 7.7-6" />
        <rect className="logo-mark-node logo-mark-node-violet" x="11.5" y="13.8" width="7" height="7" rx="2.1" />
        <rect className="logo-mark-node logo-mark-node-cyan" x="29.5" y="12" width="7" height="7" rx="2.1" />
        <rect className="logo-mark-node" x="29.5" y="29.5" width="7" height="7" rx="2.1" />
        <rect className="logo-mark-node" x="11.5" y="28.5" width="7" height="7" rx="2.1" />
        <path className="logo-mark-core" d="m24 19.8 4.25 4.2L24 28.2 19.75 24l4.25-4.2Z" />
      </svg>
      {!compact && (
        <span className="cognexa-logo-wordmark">
          <span className="cognexa-logo-name">Cognexa <span className="cognexa-logo-ai">AI</span></span>
          {subtitle && <span className="cognexa-logo-subtitle">DOCUMENT INTELLIGENCE</span>}
        </span>
      )}
    </>
  );
  const sharedProps = {
    className: `cognexa-logo${compact ? " cognexa-logo-compact" : ""}${className ? ` ${className}` : ""}`,
    "aria-label": compact ? "Cognexa AI" : href ? "Cognexa AI home" : onClick ? "Cognexa AI, return to landing page" : undefined,
    role: compact && !onClick && !href ? "img" : undefined,
  };

  if (href) {
    return <a {...sharedProps} href={href}>{contents}</a>;
  }
  if (onClick) {
    return <button {...sharedProps} type="button" onClick={onClick}>{contents}</button>;
  }
  return <div {...sharedProps}>{contents}</div>;
}

export default Logo;
