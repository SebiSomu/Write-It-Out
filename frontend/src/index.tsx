/* @refresh reload */
import '@fontsource-variable/newsreader/opsz.css';
import '@fontsource-variable/instrument-sans';
import './styles/tokens.css';
import './styles/app.css';
import { render } from 'solid-js/web';
import { Route, Router } from '@solidjs/router';
import 'solid-devtools';

import Shell from './components/Shell';
import Write from './pages/Write';
import Entries from './pages/Entries';
import EntryPage from './pages/Entry';
import Settings from './pages/Settings';
import TopicLabels from './pages/TopicLabels';
import Feel from './pages/Feel';
import Feelings from './pages/Feelings';
import Timeline from './pages/Timeline';
import People from './pages/People';
import Week from './pages/Week';
import Personal from './pages/Personal';

render(
    () => (
        <Router root={Shell}>
            <Route path="/" component={Write} />
            <Route path="/entries" component={Entries} />
            <Route path="/entries/:id" component={EntryPage} />
            <Route path="/entries/:id/edit" component={Write} />
            <Route path="/entries/:id/feel" component={Feel} />
            <Route path="/timeline" component={Timeline} />
            <Route path="/people" component={People} />
            <Route path="/week" component={Week} />
            <Route path="/personal" component={Personal} />
            <Route path="/feelings" component={Feelings} />
            <Route path="/settings" component={Settings} />
            <Route path="/settings/topics" component={TopicLabels} />
            <Route path="*" component={() => <p class="page-title">This page doesn’t exist.</p>} />
        </Router>
    ),
    document.getElementById('root')!,
);
