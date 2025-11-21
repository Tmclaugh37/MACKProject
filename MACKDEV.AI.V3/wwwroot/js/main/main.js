



function InitiateTables() {
    var tables = document.querySelectorAll('.data-table-live'); 
    tables.forEach(function (tablex) {
        var filterDiv = document.createElement('div');
        filterDiv.className = 'data-table-filter';
        var searchDiv = document.createElement('div');
        searchDiv.className = 'data-table-search';
        //var searchLabel = document.createElement('label');
        //searchLabel.className = 'md';
        //searchLabel.textContent = 'Search';
        var searchInput = document.createElement('input');
        searchInput.type = 'text';
        searchInput.placeholder = 'Search';
        //searchDiv.appendChild(searchLabel);
        searchDiv.appendChild(searchInput);
        filterDiv.appendChild(searchDiv);
        var containerDiv = document.createElement('div');
        containerDiv.className = 'data-table-container';
        containerDiv.id = 'exampleTable1';
        var tableElement = document.createElement('table');
        tableElement.className = 'data-table';
        var theadElement = document.createElement('thead');
        var tbodyElement = document.createElement('tbody');
        tableElement.appendChild(theadElement);
        tableElement.appendChild(tbodyElement);
        containerDiv.appendChild(tableElement);
        tablex.appendChild(filterDiv);
        tablex.appendChild(containerDiv);

        /*===============================================================*/
        function clearTableRows() {
            tablex.querySelector('.data-table').querySelector('tbody').innerHTML="";
        }

        var isinit = false;
        function populateTable(data) {
            const table = tablex.querySelector('.data-table');
            const thead = table.querySelector('thead');
            if(!isinit)
            thead.innerHTML = '<tr>' + data.headers.map(header => `<th>${header.fieldName}</th>`).join('') + '<th></th></tr>';
            const tbody = table.querySelector('tbody');
            tbody.innerHTML = tbody.innerHTML + data.data.map(row => '<tr>' + data.headers.map(header => `<td>${row[header.fieldName]}</td>`).join('') + '<td></td></tr>').join('');
            const dataTable = tablex.querySelector('.data-table');
            const headersContainer = tablex.querySelector('.data-table thead');
            const headers = tablex.querySelectorAll('.data-table thead th');
            let isResizing = false;
            let startX = 0;
            let startWidth = 0;
            let columnIndex = 0;
            var minwidthcompilation = 0;
            let handleMouseMove = null;
            let handleMouseUp = null;
            if (!isinit) {
                isinit = true;
                headers.forEach(function (header, index) {
                    if (index != headers.length - 1) {
                        //Resize Handles
                        const handle = document.createElement('div');
                        handle.className = 'resize-handle';
                        header.appendChild(handle);
                        handle.addEventListener('mousedown', function (event) {
                            isResizing = true;
                            startX = event.clientX + headersContainer.scrollLeft;
                            startWidth = header.clientWidth;
                            columnIndex = index;
                            document.body.style.userSelect = 'none';
                            handleMouseMove = function (event) {
                                onMouseMove(event);
                            };
                            handleMouseUp = function (event) {
                                onMouseUp(event);
                            };
                            tablex.addEventListener('mousemove', handleMouseMove);
                            tablex.addEventListener('mouseup', handleMouseUp);
                            hwef3rf4f = dataTable.clientWidth;
                        });
                        minwidthcompilation += header.clientWidth;
                        //Sorting 
                        header.addEventListener('mousedown', function (event) {

                            if (header.contains(event.target) && event.target == header) {
                                const hasDescOrderFilter = filters.filters.some(filter => filter.type === 'order' && filter.action === 'desc');

                                filters.filters = filters.filters.filter(filter => filter.type !== 'order');
                                if (hasDescOrderFilter) {
                                    filters.filters.push({
                                        field: header.textContent,
                                        type: 'order',
                                        action: 'asc',
                                        dataType: 'string'
                                    });
                                } else {
                                    filters.filters.push({
                                        field: header.textContent,
                                        type: 'order',
                                        action: 'desc',
                                        dataType: 'string'
                                    });
                                }
                                if (!gettingData) {
                                    gettingData = true;
                                    console.log("[][][sorting][][]")
                                    clearTableRows();
                                    filters.limit.start = 0;
                                    filters.limit.maxrecord = -1;
                                    getTableData(() => {
                                        gettingData = false; // Reset the flag when the operation is complete
                                    });
                                }
                            }
                        });
                        var startwidth = header.clientWidth;
                        header.style.width = startwidth+'px';
                        header.style.maxWidth = startwidth + 'px';
                    }
                });
            dataTable.style.width = minwidthcompilation + 'px';
            dataTable.style.maxWidth = minwidthcompilation + 'px';
            var hwef3rf4f = minwidthcompilation;
            function onMouseMove(event) {
                if (isResizing) {
                    const deltaX = event.clientX + headersContainer.scrollLeft - startX;
                    const newWidth = startWidth + deltaX;
                    headers[columnIndex].style.width = newWidth + 'px';
                    headers[columnIndex].style.maxWidth = newWidth + 'px';
                    const cells = tablex.querySelectorAll(`.data-table tbody tr td:nth-child(${columnIndex + 1})`);
                   // cells.forEach(function (cell) {
                   //     cell.style.width = newWidth + 'px';
                    //    cell.style.maxWidth = newWidth + 'px';
                   // });
                    var wefwef = hwef3rf4f + deltaX;
                    dataTable.style.width = wefwef + 'px';
                    dataTable.style.maxWidth = wefwef + 'px';
                    document.body.style.cursor = 'ew-resize';//ew-resize
                }
            }
            function onMouseUp() {
                if (isResizing) {
                    document.body.style.userSelect = '';
                    tablex.removeEventListener('mousemove', handleMouseMove);
                    tablex.removeEventListener('mouseup', handleMouseUp);
                    isResizing = false;
                    document.body.style.cursor = 'pointer';//ew-resize
                }
            }
            containerDiv.addEventListener('scroll', handleTableScroll);
            function handleTableScroll(event) {
                const scrollPosition = containerDiv.scrollTop + containerDiv.clientHeight;
                if (scrollPosition >= containerDiv.scrollHeight - (containerDiv.scrollHeight/10 / tbody.querySelectorAll('tr').length) && tbody.querySelectorAll('tr').length > filters.limit.records - 1) {
                    getMoreData(1);
                } else if (scrollPosition <= 285+tablex.clientHeight / 5) {
                    //getMoreData(-1);
                }
                //console.log("scrollpos:" + scrollPosition + " " + (tablex.clientHeight / 5)) 
            }
        }
        }
        const filterTable = () => { 
            var cleared = false;
            var countdwef = 0;
            while (!cleared) {
                countdwef++;
                if (countdwef > 5) cleared = true;
               if (!gettingData) {
                   cleared = true;
                gettingData = true;
                    console.log("[][][][][]")
                    clearTableRows();
                    filters.search = input.value.toLowerCase();
                    filters.limit.start = 0;
                    filters.limit.maxrecord = -1;
                    getTableData(() => {
                        gettingData = false; // Reset the flag when the operation is complete
                    });
                }
            }
        };
        const input = tablex.querySelector('.data-table-search input');
        input.addEventListener('input', function () {  filterTable();  });
        async function fetchData(filters) {
            const response = await fetch(`/api/uitabledata`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(filters),
            });
            if (!response.ok) {
                throw new Error(`Error: ${response.status}`);
            }
            return response.json();
        }
        function getTableData() {
            fetchData(filters)
                .then(data => {
                    //console.log("HEADERS")
                    //console.log(JSON.stringify(data.headers))
                    if (data.headers && data.headers.length > 0) { filters.headers = data.headers; }
                    if ((data.data.length < filters.limit.records || data.data.length == 0)&&filters.limit.maxrecord==-1) {
                        filters.limit.maxrecord = filters.limit.start+data.data.length;
                    }
                    populateTable(data);
                    gettingData = false;
                })
                .catch(error => {
                    console.error('Error fetching data:', error);
                });
        }
        var gettingData = false;
        function getMoreData(dir) {
            console.log("dir: " + dir)
            //var tempLimitOffset_storeoldvalue = filters.limit.records;
            if (!gettingData) {
                var change = 0;
                if (dir==-1) {
                    change = (filters.limit.start - filters.limit.records) 
                    if (filters.limit.start + change < 0) {
                        change = change - (filters.limit.start + change) 
                        //remove records if too many already
                        var owief = tablex.querySelectorAll('.data-table tbody tr');
                        if (owief.length > filters.limit.records * 2) {
                            var countrow = 0;
                            owief.forEach(function (row) {
                                countrow++;
                                if (countrow <= filters.limit.records) {
                                 //   row.remove(); 
                                }
                            });
                            console.log("REMOVE UPPER ROW")
                        }

                    }
                }
                if (dir == 1) {
                    change = (filters.limit.start + filters.limit.records); 
                    var owief = tablex.querySelectorAll('.data-table tbody tr');
                    if (owief.length > filters.limit.records) {
                        for (let i = owief.length - 1; i >= 0; i--) {
                            var row = owief[i];
                            countrow++; 
                            if (countrow < filters.limit.records) {
                                // Remove the row from the array
                               // owief.splice(i, 1);
                            }
                        } console.log("REMOVE LOWER ROW")
                    }
                }
                var owief = tablex.querySelectorAll('.data-table tbody tr');
                console.log("ROWS IN TABLE:" + owief.length)
                if (change > 0 && gettingData == false) {//if (change != 0)  
                    if (filters.limit.maxrecord > change || filters.limit.maxrecord == -1) {
                        filters.limit.start = change;
                        gettingData = true;
                        console.log("[DATA] start:" + filters.limit.start + " Limit:" + filters.limit.records)
                        getTableData();
                    }
                }
            }
        }
        const filters = {
            viewName: JSON.parse(tablex.dataset.json).viewName,
            search: '',
            headers: [],
            filters: [
                {
                    field: 'DateCreated',
                    type: 'order',
                    action: 'desc',
                    dataType: 'string'
                },
                //{
                //    field: 'Technician',
                //   type: '=',
                //    action: 'John Doe',
                //    dataType: 'string'
                // },
                //{
                //    field: 'LineItems',
                //    type: '=',
                //    action: '1',
                //    dataType: 'number'
                //},
            ],
            limit: {
                start: 0,
                records: Math.round(tablex.clientHeight / 12),
                maxrecord: -1
            }
        };
        getTableData();
    });
}

InitiateTables();








//LEFT SIDE NAV
document.addEventListener("DOMContentLoaded", function () {
    var navItemHeads = document.querySelectorAll('.nav-item-head');

    navItemHeads.forEach(function (navItemHead) {
        navItemHead.addEventListener('click', function () {
            var navItem = this.parentElement;

            if (navItem.classList.contains('active')) {
                navItem.classList.remove('active');
            } else {
                navItem.classList.add('active');
            }
        });
    });
});
document.addEventListener("DOMContentLoaded", function () {
    // Get the current page URL
    var currentUrl = window.location.pathname;

    // Find all elements with the class "nav-item-sub"
    var navItemSubs = document.querySelectorAll('.nav-item-sub');

    // Loop through each "nav-item-sub" and check if its URL matches the current URL
    navItemSubs.forEach(function (navItemSub) {
        var targetUrl = navItemSub.getAttribute('data-target-url');

        if (currentUrl === targetUrl) {
            // If the URLs match, add the "active" class to the parent ".nav-item"
            navItemSub.closest('.nav-item').classList.add('active');
        }
    });
});