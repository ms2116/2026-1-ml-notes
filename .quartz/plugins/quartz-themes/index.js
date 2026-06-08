// Minimal stub. quartz-themes plugin is disabled in quartz.config.yaml.
// The real bundle (~42MB) is .gitignored; this stub satisfies the imports
// in .quartz/plugins/index.ts without shipping unused theme data.
const noop = () => ({});
const empty = "";
const emptyObj = {};

export const AspectCSS = empty;
export const AspectKey = empty;
export const ThemeModule = emptyObj;
export const ThemeData = emptyObj;
export const ThemeMeta = emptyObj;
export const ThemeOptions = emptyObj;
export const CALLOUT_ALIASES = emptyObj;
export const CALLOUT_ICON_MAP = emptyObj;
export const CHECKBOX_ICON_MAP = emptyObj;
export const generateCalloutIconCSS = () => empty;
export const generateCheckboxIconCSS = () => empty;
export const getAvailableThemes = () => [];
export const getThemeMeta = () => emptyObj;
export const loadTheme = noop;
export const registerTheme = noop;
export const resolveCalloutIcon = () => empty;
export const resolveCheckboxIcon = () => empty;
export const resolveThemeId = (id) => id;

// Plugin factory exports
export const QuartzTheme = noop;
export const QuartzThemes = noop;
export const quartzThemes = noop;
export const transformer = () => ({ textTransform: (_, t) => t });

export default { QuartzTheme, QuartzThemes, quartzThemes, transformer };
