// voicenav-ax: exposes the macOS Accessibility (AX) tree to the voicenav Python app.
//
// Protocol: one JSON object per line on stdin, one per line on stdout.
//   request   {"id": 1, "method": "tree", "params": {...}}
//   response  {"id": 1, "result": {...}}   or   {"id": 1, "error": {"code": "...", "message": "...", "data": {...}}}
//
// Run with no arguments (or --serve) for the long-lived stdio server the Python app uses.
// Run `voicenav-ax <method> --param value ...` for a one-shot call that pretty-prints the result,
// e.g. `voicenav-ax tree --app Finder` or `voicenav-ax menu --app Notes --path '["File"]'`.
//
// Coordinates are global logical points, origin at the top-left of the primary display, which is
// the same space pyautogui uses.
//
// Permission: macOS attributes Accessibility to the app that launched this process (Terminal,
// iTerm, ...), so it works without signing as long as that app has Accessibility turned on.

import AppKit
import ApplicationServices
import Foundation

let helperVersion = "0.1.0"

typealias JSON = [String: Any]

struct HelperError: Error {
    let code: String
    let message: String
    var data: JSON? = nil

    init(_ code: String, _ message: String, data: JSON? = nil) {
        self.code = code
        self.message = message
        self.data = data
    }
}

// MARK: - AX primitives

enum AX {
    static let systemWide: AXUIElement = AXUIElementCreateSystemWide()

    static func value(_ el: AXUIElement, _ name: String) -> CFTypeRef? {
        var out: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(el, name as CFString, &out)
        return err == .success ? out : nil
    }

    static func stringify(_ v: CFTypeRef) -> String? {
        if let s = v as? String { return s }
        if let a = v as? NSAttributedString { return a.string }
        if let n = v as? NSNumber { return n.stringValue }
        return nil
    }

    static func string(_ el: AXUIElement, _ name: String) -> String? {
        guard let v = value(el, name) else { return nil }
        return stringify(v)
    }

    static func element(_ el: AXUIElement, _ name: String) -> AXUIElement? {
        guard let v = value(el, name), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return (v as! AXUIElement)
    }

    static func elements(_ el: AXUIElement, _ name: String) -> [AXUIElement] {
        guard let v = value(el, name) else { return [] }
        return (v as? [AXUIElement]) ?? []
    }

    static func point(_ v: CFTypeRef?) -> CGPoint? {
        guard let v = v, CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var p = CGPoint.zero
        return AXValueGetValue(v as! AXValue, .cgPoint, &p) ? p : nil
    }

    static func size(_ v: CFTypeRef?) -> CGSize? {
        guard let v = v, CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var s = CGSize.zero
        return AXValueGetValue(v as! AXValue, .cgSize, &s) ? s : nil
    }

    static func bool(_ v: CFTypeRef?) -> Bool? {
        guard let v = v else { return nil }
        return (v as? NSNumber)?.boolValue
    }

    static func actions(_ el: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(el, &names) == .success, let list = names as? [String] else { return [] }
        return list
    }

    /// Several attributes in one round trip to the target app. Missing ones are left out.
    static func multi(_ el: AXUIElement, _ names: [String]) -> [String: CFTypeRef] {
        var out: CFArray?
        let err = AXUIElementCopyMultipleAttributeValues(
            el, names as CFArray, AXCopyMultipleAttributeOptions(rawValue: 0), &out)
        var result: [String: CFTypeRef] = [:]
        guard err == .success, let values = out as? [AnyObject] else { return result }
        for (i, name) in names.enumerated() where i < values.count {
            let v = values[i]
            if v is NSNull { continue }
            if CFGetTypeID(v) == AXValueGetTypeID() && AXValueGetType(v as! AXValue) == .axError { continue }
            result[name] = v
        }
        return result
    }

    static func isSettable(_ el: AXUIElement, _ name: String) -> Bool {
        var settable: DarwinBoolean = false
        guard AXUIElementIsAttributeSettable(el, name as CFString, &settable) == .success else { return false }
        return settable.boolValue
    }

    @discardableResult
    static func setBool(_ el: AXUIElement, _ name: String, _ v: Bool) -> Bool {
        // An NSNumber made from a Bool is the CFBoolean singleton AX expects.
        return AXUIElementSetAttributeValue(el, name as CFString, NSNumber(value: v)) == .success
    }

    static func pid(_ el: AXUIElement) -> pid_t {
        var pid: pid_t = 0
        AXUIElementGetPid(el, &pid)
        return pid
    }
}

// MARK: - Element snapshots

/// Actions that do something when spoken ("press it"). AXShowMenu and AXScrollToVisible sit on
/// almost every element and say nothing about what the element is for.
let meaningfulActions: Set<String> = ["AXPress", "AXConfirm", "AXPick", "AXIncrement", "AXDecrement", "AXOpen", "AXCancel"]
let textInputRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"]
let controlRoles: Set<String> = [
    "AXSlider", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXDisclosureTriangle",
    "AXIncrementor", "AXDateField", "AXColorWell", "AXTabGroup",
]
let containerRoles: Set<String> = [
    "AXGroup", "AXSplitGroup", "AXScrollArea", "AXLayoutArea", "AXLayoutItem", "AXUnknown", "AXSplitter",
    "AXMatte", "AXRuler", "AXGrowArea", "AXValueIndicator",
]
let listRoles: Set<String> = ["AXTable", "AXOutline", "AXList", "AXBrowser"]

let snapshotAttributes = [
    "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue", "AXIdentifier",
    "AXPlaceholderValue", "AXEnabled", "AXFocused", "AXPosition", "AXSize",
]

struct Snapshot {
    let el: AXUIElement
    var role = ""
    var subrole = ""
    var title = ""
    var desc = ""
    var value = ""
    var identifier = ""
    var placeholder = ""
    var label = ""  // for rows: the text inside them
    var enabled = true
    var focused = false
    var frame: CGRect? = nil
    var actions: [String] = []
    var children: [AXUIElement] = []

    var actionable: Bool {
        !Set(actions).isDisjoint(with: meaningfulActions) || textInputRoles.contains(role)
    }

    var describe: String {
        let name = title.isEmpty ? (desc.isEmpty ? (identifier.isEmpty ? label : identifier) : desc) : title
        let r = role.hasPrefix("AX") ? String(role.dropFirst(2)) : role
        return name.isEmpty ? r : "\(r) \"\(name)\""
    }
}

func clip(_ s: String, _ n: Int) -> String {
    let t = s.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "\n", with: " ")
    return t.count > n ? String(t.prefix(n)) + "…" : t
}

func snapshot(_ el: AXUIElement, children: Bool = false, actions: Bool = true) -> Snapshot {
    let a = AX.multi(el, snapshotAttributes)
    var s = Snapshot(el: el)
    s.role = a["AXRole"].flatMap(AX.stringify) ?? ""
    s.subrole = a["AXSubrole"].flatMap(AX.stringify) ?? ""
    s.title = clip(a["AXTitle"].flatMap(AX.stringify) ?? "", 120)
    s.desc = clip(a["AXDescription"].flatMap(AX.stringify) ?? "", 120)
    s.identifier = a["AXIdentifier"].flatMap(AX.stringify) ?? ""
    s.placeholder = clip(a["AXPlaceholderValue"].flatMap(AX.stringify) ?? "", 80)
    if s.subrole != "AXSecureTextField" {
        s.value = clip(a["AXValue"].flatMap(AX.stringify) ?? "", 120)
    }
    s.enabled = AX.bool(a["AXEnabled"]) ?? true
    s.focused = AX.bool(a["AXFocused"]) ?? false
    if let p = AX.point(a["AXPosition"]), let z = AX.size(a["AXSize"]) {
        s.frame = CGRect(origin: p, size: z)
    }
    if actions {
        s.actions = AX.actions(el)
        if s.role == "AXRow" { s.label = rowLabel(el) }
    }
    if children { s.children = childrenOf(el, role: s.role) }
    return s
}

func childrenOf(_ el: AXUIElement, role: String) -> [AXUIElement] {
    if listRoles.contains(role) {
        // Only what is on screen: a mailbox can have thousands of rows.
        let rows = AX.elements(el, "AXVisibleRows")
        if !rows.isEmpty { return rows }
        let visible = AX.elements(el, "AXVisibleChildren")
        if !visible.isEmpty { return visible }
    }
    return AX.elements(el, "AXChildren")
}

/// The text inside a table row, so "the email from Ana" can be found without a screenshot.
func rowLabel(_ row: AXUIElement) -> String {
    var parts: [String] = []
    var budget = 40
    func visit(_ el: AXUIElement, _ depth: Int) {
        if depth > 3 || budget <= 0 || parts.joined(separator: " ").count > 100 { return }
        budget -= 1
        let a = AX.multi(el, ["AXRole", "AXValue", "AXTitle", "AXDescription"])
        let role = a["AXRole"].flatMap(AX.stringify) ?? ""
        if role == "AXStaticText" || role == "AXTextField" {
            if let v = a["AXValue"].flatMap(AX.stringify), !v.isEmpty { parts.append(v) }
        } else if let t = a["AXTitle"].flatMap(AX.stringify), !t.isEmpty {
            parts.append(t)
        }
        for c in AX.elements(el, "AXChildren") { visit(c, depth + 1) }
    }
    for c in AX.elements(row, "AXChildren") { visit(c, 1) }
    return clip(parts.joined(separator: " · "), 120)
}

func validFrame(_ f: CGRect?) -> [Int]? {
    guard let f = f else { return nil }
    let nums = [f.origin.x, f.origin.y, f.size.width, f.size.height]
    guard nums.allSatisfy({ $0.isFinite && abs($0) < 1_000_000 }) else { return nil }
    return nums.map { Int($0.rounded()) }
}

func isInteresting(_ s: Snapshot) -> Bool {
    if let f = s.frame, f.size.width <= 0 || f.size.height <= 0 { return false }
    if s.actionable || controlRoles.contains(s.role) { return true }
    if s.role == "AXRow" { return !s.label.isEmpty }
    if s.role == "AXWindow" || s.role == "AXSheet" || s.role == "AXWebArea" { return true }
    if containerRoles.contains(s.role) { return !s.title.isEmpty || !s.desc.isEmpty }
    if s.role == "AXMenu" || s.role == "AXMenuItem" { return !s.title.isEmpty }
    return !(s.title.isEmpty && s.desc.isEmpty && s.value.isEmpty)
}

final class Registry {
    private var map: [String: AXUIElement] = [:]
    private var next = 1

    func add(_ el: AXUIElement) -> String {
        if map.count > 200_000 { map.removeAll() }
        let id = "e\(next)"
        next += 1
        map[id] = el
        return id
    }

    func get(_ id: String) -> AXUIElement? { map[id] }
}

let registry = Registry()

func nodeJSON(_ s: Snapshot, depth: Int = 0, register: Bool = true) -> JSON {
    var j: JSON = ["role": s.role, "depth": depth]
    if register { j["id"] = registry.add(s.el) }
    if !s.subrole.isEmpty { j["subrole"] = s.subrole }
    if !s.title.isEmpty { j["title"] = s.title }
    if !s.desc.isEmpty { j["desc"] = s.desc }
    if !s.value.isEmpty { j["value"] = s.value }
    if !s.identifier.isEmpty { j["identifier"] = s.identifier }
    if !s.placeholder.isEmpty { j["placeholder"] = s.placeholder }
    if !s.label.isEmpty { j["label"] = s.label }
    if !s.enabled { j["enabled"] = false }
    if s.focused { j["focused"] = true }
    if let f = validFrame(s.frame) { j["frame"] = f }
    let acts = s.actions.filter { meaningfulActions.contains($0) }
    if !acts.isEmpty { j["actions"] = acts }
    return j
}

// MARK: - Apps and windows

struct AppRef {
    let el: AXUIElement
    let pid: pid_t
    let name: String
    let bundle: String

    var json: JSON { ["app": name, "bundle": bundle, "pid": Int(pid)] }
}

var accessibilityEnabledPids = Set<pid_t>()

func appRef(pid: pid_t, el: AXUIElement? = nil) -> AppRef {
    let running = NSRunningApplication(processIdentifier: pid)
    let appEl = el ?? AXUIElementCreateApplication(pid)
    if !accessibilityEnabledPids.contains(pid) {
        // Electron apps (Slack, VS Code, ...) only build their tree when asked to.
        AX.setBool(appEl, "AXManualAccessibility", true)
        accessibilityEnabledPids.insert(pid)
    }
    return AppRef(el: appEl, pid: pid, name: running?.localizedName ?? "", bundle: running?.bundleIdentifier ?? "")
}

func frontmostApp() throws -> AppRef {
    // Asked of the accessibility system rather than NSWorkspace, which can be stale in a
    // process that is mostly blocked reading stdin.
    if let appEl = AX.element(AX.systemWide, "AXFocusedApplication") {
        return appRef(pid: AX.pid(appEl), el: appEl)
    }
    if let app = NSWorkspace.shared.frontmostApplication {
        return appRef(pid: app.processIdentifier)
    }
    throw HelperError("no_app", "No app is in front.")
}

func findApp(_ spec: String?) throws -> AppRef {
    let raw = (spec ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    if raw.isEmpty || raw.lowercased() == "frontmost" { return try frontmostApp() }
    if let pid = Int32(raw) { return appRef(pid: pid) }
    let want = raw.lowercased()
    let apps = NSWorkspace.shared.runningApplications
    let match = apps.first(where: { $0.bundleIdentifier?.lowercased() == want })
        ?? apps.first(where: { $0.localizedName?.lowercased() == want && $0.activationPolicy == .regular })
        ?? apps.first(where: { $0.localizedName?.lowercased() == want })
        ?? apps.first(where: { ($0.localizedName?.lowercased().contains(want) ?? false) && $0.activationPolicy == .regular })
    guard let app = match else {
        throw HelperError("app_not_running", "No running app matches \"\(raw)\". Open it first.")
    }
    return appRef(pid: app.processIdentifier)
}

func windowRoot(_ app: AppRef) throws -> AXUIElement {
    if let w = AX.element(app.el, "AXFocusedWindow") ?? AX.element(app.el, "AXMainWindow")
        ?? AX.elements(app.el, "AXWindows").first
    {
        return w
    }
    throw HelperError("no_window", "\(app.name.isEmpty ? "That app" : app.name) has no open window.")
}

func activate(_ app: AppRef) {
    guard let running = NSRunningApplication(processIdentifier: app.pid), !running.isActive else { return }
    running.activate(options: [])
}

// MARK: - Tree

func walk(roots: [AXUIElement], maxNodes: Int, maxDepth: Int, register: Bool = true) -> (nodes: [JSON], truncated: Bool) {
    var out: [JSON] = []
    var truncated = false
    var visited = 0
    let visitBudget = maxNodes * 25

    func visit(_ el: AXUIElement, _ depth: Int, _ outDepth: Int, root: Bool) {
        if out.count >= maxNodes || visited >= visitBudget {
            truncated = true
            return
        }
        if depth > maxDepth { return }
        visited += 1
        let s = snapshot(el, children: true)
        var childDepth = outDepth
        if root || isInteresting(s) {
            out.append(nodeJSON(s, depth: outDepth, register: register))
            childDepth = outDepth + 1
        }
        for c in s.children {
            if truncated { return }
            visit(c, depth + 1, childDepth, root: false)
        }
    }

    for r in roots {
        if truncated { break }
        visit(r, 0, 0, root: true)
    }
    return (out, truncated)
}

func tree(_ p: JSON) throws -> JSON {
    let app = try findApp(p["app"] as? String)
    let scope = (p["scope"] as? String) ?? "window"
    let maxNodes = max(10, min(2000, (p["max_nodes"] as? Int) ?? 200))
    let maxDepth = max(3, min(60, (p["max_depth"] as? Int) ?? 30))
    // register: false for polling (settle fingerprints): no ids are handed out, so the
    // ids the model holds stay valid however often the window is polled.
    let register = (p["register"] as? Bool) ?? true
    var roots: [AXUIElement]
    switch scope {
    case "app":
        roots = AX.elements(app.el, "AXWindows")
        if roots.isEmpty { roots = [try windowRoot(app)] }
    case "menubar":
        guard let bar = AX.element(app.el, "AXMenuBar") else {
            throw HelperError("no_menubar", "\(app.name) has no menu bar.")
        }
        roots = [bar]
    default:
        roots = [try windowRoot(app)]
    }
    let (nodes, truncated) = walk(roots: roots, maxNodes: maxNodes, maxDepth: maxDepth, register: register)
    var j = app.json
    j["window"] = roots.first.flatMap { AX.string($0, "AXTitle") } ?? ""
    j["nodes"] = nodes
    j["truncated"] = truncated
    return j
}

// MARK: - Locators: find the same element again later, without coordinates

func locatorFields(_ s: Snapshot) -> JSON? {
    var j: JSON = ["role": s.role]
    if !s.identifier.isEmpty {
        j["identifier"] = s.identifier
        return j
    }
    if s.title.isEmpty && s.desc.isEmpty { return nil }
    if !s.subrole.isEmpty { j["subrole"] = s.subrole }
    if !s.title.isEmpty { j["title"] = s.title }
    if !s.desc.isEmpty { j["desc"] = s.desc }
    return j
}

func matches(_ s: Snapshot, _ loc: JSON) -> Bool {
    guard (loc["role"] as? String) == s.role else { return false }
    if let ident = loc["identifier"] as? String { return ident == s.identifier }
    if let sub = loc["subrole"] as? String, sub != s.subrole { return false }
    if (loc["title"] as? String ?? "") != s.title { return false }
    if (loc["desc"] as? String ?? "") != s.desc { return false }
    return true
}

func search(_ root: AXUIElement, limit: Int = 4000, where pred: (Snapshot) -> Bool) -> [Snapshot] {
    var found: [Snapshot] = []
    var queue: [AXUIElement] = [root]
    var seen = 0
    var i = 0
    while i < queue.count && seen < limit {
        let el = queue[i]
        i += 1
        seen += 1
        let s = snapshot(el, children: true, actions: false)
        if pred(s) { found.append(s) }
        queue.append(contentsOf: s.children)
    }
    return found
}

func ancestorRoles(_ el: AXUIElement) -> [String] {
    var roles: [String] = []
    var cur = el
    for _ in 0..<40 {
        guard let parent = AX.element(cur, "AXParent") else { break }
        roles.append(AX.string(parent, "AXRole") ?? "")
        cur = parent
    }
    return roles
}

/// A locator for `el`, plus how many elements in its window share it. Only a locator with
/// count 1 is safe to replay.
func makeLocator(_ el: AXUIElement, _ s: Snapshot) -> JSON? {
    guard var loc = locatorFields(s) else { return nil }
    let app = appRef(pid: AX.pid(el))
    loc["bundle"] = app.bundle
    loc["app"] = app.name
    let root: AXUIElement?
    if ancestorRoles(el).contains("AXMenuBar") {
        loc["scope"] = "menubar"
        root = AX.element(app.el, "AXMenuBar")
    } else {
        root = AX.element(el, "AXWindow") ?? (try? windowRoot(app))
    }
    guard let r = root else { return nil }
    let found = search(r) { matches($0, loc) }
    let isSelf = found.contains { CFEqual($0.el, el) }
    loc["count"] = isSelf ? found.count : 0
    return loc
}

func resolve(_ loc: JSON) throws -> AXUIElement {
    let app = try findApp((loc["bundle"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? (loc["app"] as? String))
    let root: AXUIElement
    if (loc["scope"] as? String) == "menubar" {
        guard let bar = AX.element(app.el, "AXMenuBar") else { throw HelperError("no_menubar", "\(app.name) has no menu bar.") }
        root = bar
    } else {
        root = try windowRoot(app)
    }
    let found = search(root) { matches($0, loc) }
    let what = describeLocator(loc)
    if let nth = loc["nth"] as? Int {
        guard nth >= 0 && nth < found.count else {
            throw HelperError("not_found", "\(what) is not in \(app.name)'s front window.")
        }
        return found[nth].el
    }
    if found.isEmpty { throw HelperError("not_found", "\(what) is not in \(app.name)'s front window.") }
    if found.count > 1 { throw HelperError("ambiguous", "\(found.count) elements match \(what) in \(app.name).") }
    return found[0].el
}

func describeLocator(_ loc: JSON) -> String {
    let role = (loc["role"] as? String ?? "element").replacingOccurrences(of: "AX", with: "")
    let name = (loc["title"] as? String) ?? (loc["desc"] as? String) ?? (loc["identifier"] as? String) ?? ""
    return name.isEmpty ? role : "\(role) \"\(name)\""
}

func normalizeName(_ s: String) -> String {
    var t = s.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    for suffix in ["…", "..."] where t.hasSuffix(suffix) { t = String(t.dropLast(suffix.count)) }
    return t.trimmingCharacters(in: .whitespaces)
}

/// Actionable elements in the front window whose label is `name` (exact first, then contains).
func findByName(_ app: AppRef, _ name: String) throws -> [Snapshot] {
    let want = normalizeName(name)
    guard !want.isEmpty else { throw HelperError("bad_params", "name is empty") }
    let root = try windowRoot(app)
    let candidates = search(root) { s in
        let labels = [s.title, s.desc, s.placeholder].map(normalizeName).filter { !$0.isEmpty }
        return !labels.isEmpty && labels.contains(where: { $0.contains(want) })
    }
    let actionable = candidates.map { snapshot($0.el) }.filter { $0.actionable && $0.enabled }
    let exact = actionable.filter { s in [s.title, s.desc, s.placeholder].map(normalizeName).contains(want) }
    return exact.isEmpty ? actionable : exact
}

// MARK: - Acting on elements

func target(_ p: JSON) throws -> AXUIElement {
    if let id = p["element"] as? String {
        guard let el = registry.get(id) else {
            throw HelperError("stale", "Element \(id) is unknown. Call ui_tree again for fresh ids.")
        }
        return el
    }
    if let loc = p["locator"] as? JSON { return try resolve(loc) }
    if let name = p["name"] as? String {
        let app = try findApp(p["app"] as? String)
        let found = try findByName(app, name)
        if found.isEmpty {
            throw HelperError("not_found", "No control labelled \"\(name)\" in \(app.name)'s front window.")
        }
        if found.count > 1 {
            let names = found.prefix(6).map { $0.describe }.joined(separator: ", ")
            throw HelperError("ambiguous", "\(found.count) controls match \"\(name)\": \(names).")
        }
        return found[0].el
    }
    throw HelperError("bad_params", "Give element, locator or name.")
}

func freshSnapshot(_ el: AXUIElement) throws -> Snapshot {
    let s = snapshot(el)
    if s.role.isEmpty {
        throw HelperError("stale", "That element no longer exists. Call ui_tree again for fresh ids.")
    }
    return s
}

func withLocator(_ j: inout JSON, _ p: JSON, _ el: AXUIElement, _ s: Snapshot) {
    if (p["want_locator"] as? Bool) == true, let loc = makeLocator(el, s) { j["locator"] = loc }
}

func press(_ p: JSON) throws -> JSON {
    let el = try target(p)
    let s = try freshSnapshot(el)
    if !s.enabled { throw HelperError("disabled", "\(s.describe) is disabled.") }
    var j: JSON = ["element": nodeJSON(s)]
    withLocator(&j, p, el, s)  // before acting: pressing may change the window
    for action in ["AXPress", "AXConfirm", "AXPick", "AXOpen"] where s.actions.contains(action) {
        let err = AXUIElementPerformAction(el, action as CFString)
        if err == .success {
            j["done"] = action
            return j
        }
        if err == .cannotComplete {
            // Typical when the press opens a modal dialog: the app is busy, not failed.
            j["done"] = action
            j["note"] = "The app did not confirm the press; check the screen."
            return j
        }
        throw HelperError("ax_error", "\(action) on \(s.describe) failed (AXError \(err.rawValue)).")
    }
    if textInputRoles.contains(s.role), AX.setBool(el, "AXFocused", true) {
        j["done"] = "AXFocused"
        return j
    }
    if AX.isSettable(el, "AXSelected"), AX.setBool(el, "AXSelected", true) {
        j["done"] = "AXSelected"
        return j
    }
    var data: JSON = ["actions": s.actions]
    if let f = validFrame(s.frame) { data["frame"] = f }
    throw HelperError("no_action", "\(s.describe) has no press action.", data: data)
}

func setValue(_ p: JSON) throws -> JSON {
    guard let text = p["text"] as? String else { throw HelperError("bad_params", "text is required") }
    let el = try target(p)
    let s = try freshSnapshot(el)
    guard AX.isSettable(el, "AXValue") else {
        var data: JSON = [:]
        if let f = validFrame(s.frame) { data["frame"] = f }
        throw HelperError("not_settable", "\(s.describe) does not accept a value; click it and type instead.", data: data)
    }
    var j: JSON = [:]
    withLocator(&j, p, el, s)
    AX.setBool(el, "AXFocused", true)
    let err = AXUIElementSetAttributeValue(el, "AXValue" as CFString, text as CFString)
    guard err == .success else {
        throw HelperError("ax_error", "Setting the value of \(s.describe) failed (AXError \(err.rawValue)).")
    }
    j["done"] = "AXValue"
    j["element"] = nodeJSON(snapshot(el))
    return j
}

func focus(_ p: JSON) throws -> JSON {
    let el = try target(p)
    let s = try freshSnapshot(el)
    let app = appRef(pid: AX.pid(el))
    activate(app)
    if s.role == "AXWindow" {
        _ = AXUIElementPerformAction(el, "AXRaise" as CFString)
        AX.setBool(el, "AXMain", true)
    } else {
        AX.setBool(el, "AXFocused", true)
    }
    return ["done": "focus", "element": nodeJSON(s)]
}

// MARK: - Menus

func menuItems(of el: AXUIElement) -> [AXUIElement] {
    let kids = AX.elements(el, "AXChildren")
    if AX.string(el, "AXRole") == "AXMenuBar" { return kids }
    if let menu = kids.first(where: { AX.string($0, "AXRole") == "AXMenu" }) {
        return AX.elements(menu, "AXChildren")
    }
    return []
}

func shortcut(_ el: AXUIElement) -> String? {
    guard let ch = AX.string(el, "AXMenuItemCmdChar"), !ch.isEmpty else { return nil }
    let mods = (AX.value(el, "AXMenuItemCmdModifiers") as? NSNumber)?.intValue ?? 0
    var parts: [String] = []
    if mods & 8 == 0 { parts.append("cmd") }
    if mods & 4 != 0 { parts.append("ctrl") }
    if mods & 2 != 0 { parts.append("alt") }
    if mods & 1 != 0 { parts.append("shift") }
    parts.append(ch.lowercased())
    return parts.joined(separator: "+")
}

func pickMenu(_ items: [AXUIElement], _ name: String) throws -> AXUIElement {
    let want = normalizeName(name)
    let titled = items.map { ($0, normalizeName(AX.string($0, "AXTitle") ?? "")) }.filter { !$0.1.isEmpty }
    if let exact = titled.first(where: { $0.1 == want }) { return exact.0 }
    let prefix = titled.filter { $0.1.hasPrefix(want) }
    if prefix.count == 1 { return prefix[0].0 }
    let contains = titled.filter { $0.1.contains(want) }
    if contains.count == 1 { return contains[0].0 }
    let available = titled.map { $0.1 }.prefix(30).joined(separator: ", ")
    if prefix.count + contains.count > 1 {
        throw HelperError("ambiguous", "Several menu items match \"\(name)\": \(available).")
    }
    throw HelperError("not_found", "No menu item \"\(name)\". Available: \(available).")
}

func menu(_ p: JSON) throws -> JSON {
    let app = try findApp(p["app"] as? String)
    let path = (p["path"] as? [String]) ?? []
    let shouldPress = (p["press"] as? Bool) ?? true
    guard let bar = AX.element(app.el, "AXMenuBar") else {
        throw HelperError("no_menubar", "\(app.name) has no menu bar.")
    }
    var current = bar
    var trail: [String] = []
    for name in path {
        let item = try pickMenu(menuItems(of: current), name)
        trail.append(AX.string(item, "AXTitle") ?? name)
        current = item
    }
    let children = menuItems(of: current)
    var j = app.json
    j["path"] = trail
    if !path.isEmpty && children.isEmpty && shouldPress {
        if AX.bool(AX.value(current, "AXEnabled")) == false {
            throw HelperError("disabled", "\(trail.joined(separator: " > ")) is greyed out right now.")
        }
        activate(app)
        let err = AXUIElementPerformAction(current, "AXPress" as CFString)
        guard err == .success || err == .cannotComplete else {
            throw HelperError("ax_error", "Choosing \(trail.joined(separator: " > ")) failed (AXError \(err.rawValue)).")
        }
        j["done"] = "AXPress"
        return j
    }
    j["items"] = children.compactMap { item -> JSON? in
        let title = AX.string(item, "AXTitle") ?? ""
        if title.isEmpty { return nil }  // separators
        var row: JSON = ["title": title]
        if AX.bool(AX.value(item, "AXEnabled")) == false { row["enabled"] = false }
        if let sc = shortcut(item) { row["shortcut"] = sc }
        if !menuItems(of: item).isEmpty { row["submenu"] = true }
        return row
    }
    return j
}

// MARK: - Hit testing: what is under a point

func number(_ v: Any?) -> Double? {
    if let d = v as? Double { return d }
    if let i = v as? Int { return Double(i) }
    if let n = v as? NSNumber { return n.doubleValue }
    return nil
}

func hit(_ p: JSON) throws -> JSON {
    guard let x = number(p["x"]), let y = number(p["y"]) else {
        throw HelperError("bad_params", "x and y are required")
    }
    var found: AXUIElement?
    let err = AXUIElementCopyElementAtPosition(AX.systemWide, Float(x), Float(y), &found)
    guard err == .success, var el = found else {
        throw HelperError("not_found", "No accessible element at \(Int(x)),\(Int(y)).")
    }
    var s = snapshot(el)
    var steps = 0
    // A click on a button's label text lands on the text; the button is a few levels up.
    while !s.actionable, steps < 6, let parent = AX.element(el, "AXParent") {
        let ps = snapshot(parent)
        if ps.role == "AXWindow" || ps.role == "AXApplication" || ps.role.isEmpty { break }
        el = parent
        s = ps
        steps += 1
    }
    var j = nodeJSON(s)
    j["actionable"] = s.actionable
    j["app"] = appRef(pid: AX.pid(el)).json
    if s.actionable, let loc = makeLocator(el, s) { j["locator"] = loc }
    return j
}

func focused() throws -> JSON {
    guard let el = AX.element(AX.systemWide, "AXFocusedUIElement") else {
        throw HelperError("not_found", "Nothing has keyboard focus.")
    }
    var j = nodeJSON(snapshot(el))
    j["app"] = appRef(pid: AX.pid(el)).json
    return j
}

// MARK: - Dispatch

let notTrustedMessage =
    "Accessibility is off for the app that started voicenav (your terminal). Turn it on in System Settings > "
    + "Privacy & Security > Accessibility, then quit and reopen the terminal."

func handle(_ method: String, _ p: JSON) throws -> Any {
    switch method {
    case "ping":
        return ["version": helperVersion, "trusted": AXIsProcessTrusted()]
    case "trust":
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        return ["trusted": AXIsProcessTrustedWithOptions([key: true] as CFDictionary)]
    default:
        break
    }
    guard AXIsProcessTrusted() else { throw HelperError("not_trusted", notTrustedMessage) }
    switch method {
    case "tree": return try tree(p)
    case "hit": return try hit(p)
    case "press": return try press(p)
    case "set_value": return try setValue(p)
    case "focus": return try focus(p)
    case "menu": return try menu(p)
    case "focused": return try focused()
    case "find":
        let app = try findApp(p["app"] as? String)
        guard let name = p["name"] as? String else { throw HelperError("bad_params", "name is required") }
        var j = app.json
        j["nodes"] = try findByName(app, name).prefix(20).map { nodeJSON($0) }
        return j
    case "resolve":
        guard let loc = p["locator"] as? JSON else { throw HelperError("bad_params", "locator is required") }
        return nodeJSON(snapshot(try resolve(loc)))
    default:
        throw HelperError("unknown_method", "Unknown method \(method).")
    }
}

func writeLine(_ obj: JSON) {
    var payload = obj
    if !JSONSerialization.isValidJSONObject(payload) {
        payload = ["id": obj["id"] ?? NSNull(), "error": ["code": "internal", "message": "Result was not valid JSON."]]
    }
    guard let data = try? JSONSerialization.data(withJSONObject: payload, options: []) else { return }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0A]))
}

func respond(to line: String) {
    var id: Any = NSNull()
    do {
        guard let data = line.data(using: .utf8),
              let obj = try JSONSerialization.jsonObject(with: data) as? JSON
        else { throw HelperError("bad_request", "Each line must be a JSON object.") }
        id = obj["id"] ?? NSNull()
        guard let method = obj["method"] as? String else { throw HelperError("bad_request", "method is required") }
        let result = try handle(method, (obj["params"] as? JSON) ?? [:])
        writeLine(["id": id, "result": result])
    } catch let e as HelperError {
        var err: JSON = ["code": e.code, "message": e.message]
        if let d = e.data { err["data"] = d }
        writeLine(["id": id, "error": err])
    } catch {
        writeLine(["id": id, "error": ["code": "internal", "message": "\(error)"]])
    }
}

func serve() -> Never {
    // Requests are read on a background thread and handled on the main thread, which runs the
    // main run loop so AppKit's view of running apps stays current.
    let reader = Thread {
        while let line = readLine(strippingNewline: true) {
            if line.trimmingCharacters(in: .whitespaces).isEmpty { continue }
            DispatchQueue.main.sync { respond(to: line) }
        }
        DispatchQueue.main.async { exit(0) }
    }
    reader.start()
    RunLoop.main.run()
    exit(0)
}

func parseCLIValue(_ raw: String) -> Any {
    if raw == "true" { return true }
    if raw == "false" { return false }
    if let i = Int(raw) { return i }
    if let d = Double(raw) { return d }
    if raw.hasPrefix("[") || raw.hasPrefix("{"),
       let data = raw.data(using: .utf8),
       let obj = try? JSONSerialization.jsonObject(with: data)
    {
        return obj
    }
    return raw
}

func oneShot(_ args: [String]) -> Int32 {
    let method = args[0]
    var params: JSON = [:]
    var i = 1
    while i < args.count {
        let key = args[i]
        guard key.hasPrefix("--") else {
            FileHandle.standardError.write("Unexpected argument \(key)\n".data(using: .utf8)!)
            return 2
        }
        let name = String(key.dropFirst(2)).replacingOccurrences(of: "-", with: "_")
        if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
            params[name] = parseCLIValue(args[i + 1])
            i += 2
        } else {
            params[name] = true
            i += 1
        }
    }
    do {
        let result = try handle(method, params)
        let data = try JSONSerialization.data(withJSONObject: ["result": result], options: [.prettyPrinted, .sortedKeys])
        print(String(data: data, encoding: .utf8) ?? "")
        return 0
    } catch let e as HelperError {
        FileHandle.standardError.write("\(e.code): \(e.message)\n".data(using: .utf8)!)
        return 1
    } catch {
        FileHandle.standardError.write("error: \(error)\n".data(using: .utf8)!)
        return 1
    }
}

// MARK: - Entry point

// Don't let one hung app freeze voice control: give up on any single AX call after 1.5 s.
AXUIElementSetMessagingTimeout(AX.systemWide, 1.5)

let cliArgs = Array(CommandLine.arguments.dropFirst())
if cliArgs.isEmpty || cliArgs.first == "--serve" {
    serve()
} else if cliArgs.first == "--version" {
    print(helperVersion)
} else if cliArgs.first == "--help" || cliArgs.first == "-h" {
    print("""
    voicenav-ax \(helperVersion): macOS accessibility helper for voicenav.
      voicenav-ax                      serve JSON lines on stdin/stdout (what voicenav uses)
      voicenav-ax ping                 version and whether Accessibility is allowed
      voicenav-ax tree [--app NAME] [--scope window|app|menubar] [--max-nodes N]
      voicenav-ax find --name LABEL [--app NAME]
      voicenav-ax press --name LABEL [--app NAME]
      voicenav-ax menu [--app NAME] --path '["File","New Note"]' [--press false]
      voicenav-ax hit --x X --y Y
      voicenav-ax focused
    """)
} else {
    exit(oneShot(cliArgs))
}
