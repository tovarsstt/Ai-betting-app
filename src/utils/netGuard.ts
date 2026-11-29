// Secure by default: without APP_TOKEN the app answers only this Mac. With a token it opens to the Wi-Fi and every /api call must carry it.
export const bindHost = (appToken: string | undefined): string => (appToken ? '0.0.0.0' : '127.0.0.1');

const LOCAL_ORIGIN = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;

/** Pages served by the app call it same-origin through the proxy, so only local pages ever need cross-origin access.
 *  Requests without an Origin header (curl, the proxy, same-origin GETs) are not cross-origin. */
export const isAllowedOrigin = (origin: string | undefined): boolean => !origin || LOCAL_ORIGIN.test(origin);
